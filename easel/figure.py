"""Figure construction for easel (own code; rules paraphrased in _research/How-to-draw-books/NOTES_characters.md).

figure  : a posable doll with a SPLIT torso (chest / abdomen / pelvis with its own tilt), per-style proportion tables
          (head counts), two-bone IK targets for hands and feet, and a curved LINE OF ACTION the spine is fitted to.
limb    : asymmetric two-sided contour per bone (offset muscle peaks, trowel forearm, 3-bump elbow/knee, narrow joints,
          flex bulge on the contracted side) -> one closed polygon per limb. No more symmetric capsules.
torso   : ribcage + pelvis masses joined at a waist pinch, shoulders/trapezius, oriented by chest and pelvis angles.
face    : head as a 3D ellipsoid with yaw/pitch; eye line, centre line, brow, nose, mouth, ears placed by style rules;
          polygonal eyes with a heavy upper lid; jaw types; named anchors.
hair    : outline first (volume off the skull + style mass), then tufts: lock lines from the parting along a flow
          field cut the mass; pointed cusps at the tips; strand flicks.
folds   : fold strokes chosen from the doll (bending fan inside a bent joint, pulling on the outside, gathered at a
          cinch, piled at a hem) clipped to the garment.
fist    : stepped knuckle arc, thumb wrapped over index/middle, finger split lines.
pose checks: BALANCE, CONTACT, CONTRAPPOSTO, SYMMETRY_STIFF, GESTURE_STRAIGHT, PROPORTION.
"""
import math
import numpy as np
from shapely.geometry import Polygon, Point, LineString, MultiPoint
from shapely.ops import unary_union
from shapely import affinity
from core import pen, BadOp

# ===================================================================== proportions (head units, hu)
# landmarks measured from the crown; leg = hip joint -> ankle; legs shrink for small head counts, torso stays
STYLES = {
    "real":   {"heads": 7.75, "neck": 0.38, "chest": 1.42, "abdomen": 0.62, "thigh": 1.95, "shin": 1.85, "upper_arm": 1.42, "forearm": 1.2, "hand": 0.78, "foot": 1.0},
    "hero":   {"heads": 7.0,  "neck": 0.36, "chest": 1.32, "abdomen": 0.58, "thigh": 1.78, "shin": 1.68, "upper_arm": 1.3, "forearm": 1.12, "hand": 0.75, "foot": 0.95},
    "comic":  {"heads": 5.75, "neck": 0.3,  "chest": 1.2,  "abdomen": 0.55, "thigh": 1.25, "shin": 1.15, "upper_arm": 1.05, "forearm": 0.95, "hand": 0.65, "foot": 0.8},
    "chibi":  {"heads": 3.0,  "neck": 0.12, "chest": 0.62, "abdomen": 0.32, "thigh": 0.48, "shin": 0.42, "upper_arm": 0.5, "forearm": 0.45, "hand": 0.42, "foot": 0.5},
    "anime":  {"heads": 7.0, "sh_drop": 0.10, "neck": 0.34, "chest": 1.18, "abdomen": 0.56, "thigh": 1.98, "shin": 1.92, "upper_arm": 1.12, "forearm": 1.0, "hand": 0.62, "foot": 0.8},
    "mascot": {"heads": 2.5,  "neck": 0.08, "chest": 0.5,  "abdomen": 0.26, "thigh": 0.36, "shin": 0.32, "upper_arm": 0.42, "forearm": 0.38, "hand": 0.38, "foot": 0.45},
}
BUILDS = {   # half-widths in hu
    "heroine": {"shoulder": 0.78, "rib": 0.62, "waist": 0.42, "hip": 0.72, "hip_joint": 0.36, "neck": 0.2, "bust": 0.12, "limb": 0.92},
    "hero_m":  {"shoulder": 1.05, "rib": 0.78, "waist": 0.6, "hip": 0.66, "hip_joint": 0.38, "neck": 0.28, "bust": 0.0, "limb": 1.12},
    # anime_heroine from DATA/characters (front, level): shoulder width 1.04 H (n=54), hips 1.07, torso 0.77 at the ribs, upper arm 0.30 / forearm 0.29 H wide
    "anime_heroine": {"shoulder": 0.38, "rib": 0.40, "waist": 0.32, "hip": 0.53, "hip_joint": 0.21, "neck": 0.15, "bust": 0.1, "limb": 0.74, "arm": 0.72},
    "child":   {"shoulder": 0.62, "rib": 0.55, "waist": 0.5, "hip": 0.55, "hip_joint": 0.3, "neck": 0.18, "bust": 0.0, "limb": 0.85},
    "chibi":   {"shoulder": 0.4, "rib": 0.36, "waist": 0.3, "hip": 0.38, "hip_joint": 0.19, "neck": 0.1, "bust": 0.0, "limb": 0.5},   # SD: the body is about one head wide
}
# limb contour profiles: (t, half-width in hu) for the OUTER (lateral) and INNER (medial) side; peaks deliberately offset
PROFILES = {
    "upper_arm": {"outer": [(0, .30), (.15, .34), (.45, .26), (.9, .2), (1, .19)], "inner": [(0, .22), (.5, .27), (.85, .19), (1, .18)]},
    "forearm":   {"outer": [(0, .2), (.2, .27), (.6, .19), (1, .12)], "inner": [(0, .18), (.3, .24), (.7, .16), (1, .12)]},
    "thigh":     {"outer": [(0, .42), (.15, .46), (.6, .38), (.9, .26), (1, .24)], "inner": [(0, .3), (.2, .36), (.55, .27), (.9, .2), (1, .21)]},
    "calf":      {"outer": [(0, .23), (.25, .3), (.7, .18), (1, .13)], "inner": [(0, .21), (.3, .31), (.62, .2), (.85, .15), (1, .14)]},
    "neck":      {"outer": [(0, .27), (.4, .23), (1, .2)], "inner": [(0, .24), (.55, .2), (1, .19)]},   # sternocleidomastoid side
}
JOINT_BUMPS = {"upper_arm": 3, "thigh": 3}   # 3-bump elbow / knee on the outer contour end


def _u(a): return np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
def _ang(v): return math.degrees(math.atan2(v[1], v[0]))


def two_bone_ik(a, target, l1, l2, bend=1):
    """joint b for a chain a->b->c of lengths l1, l2 reaching target (clamped); bend +1/-1 picks the elbow side"""
    a = np.asarray(a, float); t = np.asarray(target, float); d = t - a; D = float(np.hypot(*d))
    D = min(max(D, abs(l1 - l2) + 1e-3), l1 + l2 - 1e-3)
    base = math.atan2(d[1], d[0])
    cos_a = (l1 * l1 + D * D - l2 * l2) / (2 * l1 * D); al = math.acos(max(-1, min(1, cos_a)))
    th = base + bend * al
    b = a + l1 * np.array([math.cos(th), math.sin(th)])
    c = b + l2 * (t - b) / (np.hypot(*(t - b)) or 1) if np.hypot(*(t - b)) > 0 else b
    return b, c


def fit_gesture(pts, n=60):
    """line of action: quadratic Bezier through head, mid, foot control -> dense points"""
    P = np.asarray(pts, float)
    if len(P) == 3:
        a, m, b = P; c = 2 * m - (a + b) / 2          # control so the curve passes THROUGH mid
        t = np.linspace(0, 1, n)[:, None]
        return (1 - t) ** 2 * a + 2 * (1 - t) * t * c + t * t * b
    return np.asarray(pen.catmull_rom([tuple(p) for p in P], samples=12), float)


def _closest_tangent(C, p):
    i = int(np.argmin(np.hypot(*(C - p).T))); i0, i1 = max(0, i - 2), min(len(C) - 1, i + 2)
    return _ang(C[i1] - C[i0])


# ===================================================================== the figure (pose -> joints)
# ===================================================================== per-segment facing (yaw): 0 = facing the viewer, -90 / +90 = side (toward image left / right), +-180 = back
SEGMENTS = ("head", "chest", "pelvis", "thigh_n", "thigh_f", "shin_n", "shin_f", "foot_n", "foot_f")
YAW_PARENT = {"head": "chest", "chest": "pelvis", "thigh_n": "pelvis", "thigh_f": "pelvis", "shin_n": "thigh_n", "shin_f": "thigh_f", "foot_n": "shin_n", "foot_f": "shin_f"}
# twist limits between adjacent segments: (soft SEGMENT_TWIST, hard FACING_MISMATCH). chest<->pelvis 45 is a book number (TEMPLATES/bodies.md twist max_deg); the rest are estimated
TWIST_LIMITS = {("head", "chest"): (70, 90), ("chest", "pelvis"): (45, 60), ("thigh_n", "pelvis"): (60, 80), ("thigh_f", "pelvis"): (60, 80),
                ("shin_n", "thigh_n"): (15, 35), ("shin_f", "thigh_f"): (15, 35), ("foot_n", "shin_n"): (60, 90), ("foot_f", "shin_f"): (60, 90)}
TWIST_SOURCE = {("chest", "pelvis"): "book: TEMPLATES/bodies.md twist max 45 deg (hard limit 60 estimated)"}


def norm_yaw(a): return ((float(a) + 180.0) % 360.0) - 180.0
def yaw_diff(a, b): return abs(norm_yaw(float(a) - float(b)))
def is_front(y): return abs(norm_yaw(y)) <= 80
def is_back(y): return abs(norm_yaw(y)) >= 100


def segment_yaw(spec):
    """continuous yaw per segment with a twist chain: anything not given inherits its parent (pelvis <- body_yaw). None when the figure declares no yaw."""
    Y = spec.get("yaw")
    if Y is None and spec.get("body_yaw") is None: return None
    Y = dict(Y or {}); out = {"pelvis": norm_yaw(Y.get("pelvis", spec.get("body_yaw", 0.0)))}
    for k in ("chest", "head", "thigh_n", "thigh_f", "shin_n", "shin_f", "foot_n", "foot_f"):
        out[k] = norm_yaw(Y[k]) if k in Y else out[YAW_PARENT[k]]
    return out


def library_pose(pid):
    import json, os
    P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "poses.json")))["data"]["poses"]
    r = next((x for x in P if x["id"] == pid), None)
    if r is None: raise BadOp(f"no library pose '{pid}'", "`easel.py poses` lists them")
    W = r["world"]; out = {k: W[k] for k in ("head", "arm_near_upper", "arm_near_lower", "arm_far_upper", "arm_far_lower", "leg_near_upper", "leg_near_lower", "leg_far_upper", "leg_far_lower") if k in W}
    out.update({"abdomen": W["torso"], "chest": W["torso"], "neck": W["torso"]})
    if "shoe_near" in W: out["foot_near"] = W["shoe_near"]
    if "shoe_far" in W: out["foot_far"] = W["shoe_far"]
    return out


def pose(spec):
    """figure spec -> dict(joints, hu, bones, meta). spec keys: root (pelvis centre), height (crown->sole, units) or hu,
    style, build, facing (+1 = faces right / -1 = faces left: which side is 'near'), angles (WORLD degrees, y down,
    0 = right, 90 = down) for: chest, abdomen, neck, head, pelvis_tilt, arm/leg bones; ik {wr_n|wr_f|an_n|an_f:
    [x, y], bend_*: +-1}; gesture {pts: [head, mid, foot]} fits abdomen/chest/neck to the curve tangents.
    A \"rig\" key takes the 3D path (pose_rig, RIG_DOC); without it this legacy 2D path is unchanged."""
    if spec.get("rig") is not None: return pose_rig(spec)
    st = STYLES.get(spec.get("style", "hero"))
    if st is None: raise BadOp(f"unknown style {spec.get('style')}", f"one of {', '.join(STYLES)}")
    bd = BUILDS.get(spec.get("build", "heroine"))
    if bd is None: raise BadOp(f"unknown build {spec.get('build')}", f"one of {', '.join(BUILDS)}")
    heads = float(spec.get("heads", st["heads"]))
    hu = float(spec["hu"]) if spec.get("hu") else float(spec["height"]) / heads
    A = {"abdomen": -90.0, "chest": -90.0, "neck": -90.0, "head": -90.0, "pelvis_tilt": 0.0, "shoulder_tilt": 0.0,
         "arm_near_upper": 100, "arm_near_lower": 95, "arm_far_upper": 80, "arm_far_lower": 85,
         "leg_near_upper": 95, "leg_near_lower": 90, "leg_far_upper": 85, "leg_far_lower": 90, "foot_near": 10, "foot_far": 170}
    if spec.get("from_pose"):   # a pose from the measured library (WORLD degrees); explicit angles / ik still override it
        A.update(library_pose(spec["from_pose"]))
    A.update(spec.get("angles", {}))
    root = np.asarray(spec["root"], float); J = {"pelvis": root}
    g = spec.get("gesture")
    if g:
        C = fit_gesture(g["pts"]); J["_gesture"] = C
    if spec.get("crotch_frac"):   # a ratio-system division: scale the legs so the crotch sits at this fraction of the height
        st = dict(st); upper = 1 + st["neck"] + st["chest"] + st["abdomen"] + 0.3; f = float(spec["crotch_frac"])
        legs = upper / f - (upper - 0.3) - 0.12; k_ = legs / (st["thigh"] + st["shin"]); st["thigh"] *= k_; st["shin"] *= k_
    L = lambda k: st[k] * hu
    if g:   # spine bones follow the tangent of the line of action where they sit
        A["abdomen"] = _closest_tangent(C, root) if np.hypot(*(C[-1] - root)) > 0 else A["abdomen"]
        if np.dot(_u(A["abdomen"]), [0, -1]) < 0: A["abdomen"] += 180
    J["waist"] = J["pelvis"] + _u(A["abdomen"]) * L("abdomen")
    if g:
        A["chest"] = _closest_tangent(C, J["waist"])
        if np.dot(_u(A["chest"]), [0, -1]) < 0: A["chest"] += 180
    J["neck"] = J["waist"] + _u(A["chest"]) * L("chest")
    if g and "neck" not in spec.get("angles", {}):
        A["neck"] = _closest_tangent(C, J["neck"])
        if np.dot(_u(A["neck"]), [0, -1]) < 0: A["neck"] += 180
    J["chin"] = J["neck"] + _u(A["neck"]) * L("neck")
    J["crown"] = J["chin"] + _u(A["head"]) * hu
    J["head_c"] = (J["chin"] + J["crown"]) / 2
    facing = 1 if spec.get("facing", 1) >= 0 else -1
    # shoulders hang off the CHEST line, hips off the PELVIS line (tilted independently: contrapposto)
    cn = _u(A["chest"] + 90 + A.get("shoulder_tilt", 0.0))   # shoulder line (chest normal + its own tilt)
    pn = _u(-90 + 90 + A["pelvis_tilt"])  # hip line direction
    near_side = -facing               # the near shoulder is toward the viewer's side the figure faces away from
    sw = bd["shoulder"] * hu * spec.get("shoulder_scale", 1.0); hw = bd["hip_joint"] * hu
    YW = segment_yaw(spec)
    if YW:
        sw *= max(0.3, abs(math.cos(math.radians(YW["chest"])))); hw *= max(0.3, abs(math.cos(math.radians(YW["pelvis"]))))
    drop = st.get("sh_drop", 0.18) * hu              # the shoulder line sits this far below the neck pit (measured: about 1.4 H from the crown)
    J["sh_n"] = J["neck"] + cn * sw * near_side + _u(A["chest"]) * (-drop)
    J["sh_f"] = J["neck"] - cn * sw * near_side * spec.get("far_shoulder", 0.82) + _u(A["chest"]) * (-drop)
    J["hip_n"] = J["pelvis"] + pn * hw * near_side
    J["hip_f"] = J["pelvis"] - pn * hw * near_side * spec.get("far_hip", 0.9)
    lim = {"upper_arm": L("upper_arm"), "forearm": L("forearm"), "thigh": L("thigh"), "shin": L("shin")}
    ik = spec.get("ik", {}); fs = spec.get("foreshorten", {})   # bone pointing toward/away from the viewer looks shorter
    for side in ("n", "f"):
        for (a, b, c, b1, b2, l1, l2) in (("sh", "el", "wr", "arm_%s_upper", "arm_%s_lower", lim["upper_arm"] * fs.get(f"upper_arm_{side}", 1.0),
                                           lim["forearm"] * fs.get(f"forearm_{side}", 1.0)),
                                          ("hip", "kn", "an", "leg_%s_upper", "leg_%s_lower", lim["thigh"] * fs.get(f"thigh_{side}", 1.0),
                                           lim["shin"] * fs.get(f"calf_{side}", 1.0))):
            s_ = "near" if side == "n" else "far"
            A_, B_, C_ = f"{a}_{side}", f"{b}_{side}", f"{c}_{side}"
            if C_ in ik:
                bend = ik.get(f"bend_{C_}", 1)
                jb, jc = two_bone_ik(J[A_], ik[C_], l1, l2, bend)
                J[B_], J[C_] = jb, np.asarray(jc, float)
                A[b1 % s_] = _ang(J[B_] - J[A_]); A[b2 % s_] = _ang(J[C_] - J[B_])
            else:
                J[B_] = J[A_] + _u(A[b1 % s_]) * l1; J[C_] = J[B_] + _u(A[b2 % s_]) * l2
    J["hd_n"] = J["wr_n"] + _u(A.get("hand_near", A["arm_near_lower"])) * L("hand") * 0.55
    J["hd_f"] = J["wr_f"] + _u(A.get("hand_far", A["arm_far_lower"])) * L("hand") * 0.55
    for s_, nm_ in (("n", "foot_near"), ("f", "foot_far")):
        if YW:   # toes point with the foot's yaw: side-on = full length, toward the viewer = short and slightly down
            y_ = math.radians(YW[f"foot_{s_}"]); sx = math.sin(y_); toward = max(0.0, math.cos(y_))
            v_ = np.array([sx, 0.28 * toward]); J[f"toe_{s_}"] = J[f"an_{s_}"] + v_ * L("foot") * 0.85; A[nm_] = _ang(v_)
        else: J[f"toe_{s_}"] = J[f"an_{s_}"] + _u(A[nm_]) * L("foot") * 0.85
    ground = spec.get("ground_y")
    joints = {k: (float(v[0]), float(v[1])) for k, v in J.items() if not k.startswith("_")}
    bones = [("abdomen", "pelvis", "waist"), ("chest", "waist", "neck"), ("neck", "neck", "chin"), ("head", "chin", "crown"),
             ("upper_arm_n", "sh_n", "el_n"), ("forearm_n", "el_n", "wr_n"), ("upper_arm_f", "sh_f", "el_f"), ("forearm_f", "el_f", "wr_f"),
             ("thigh_n", "hip_n", "kn_n"), ("calf_n", "kn_n", "an_n"), ("thigh_f", "hip_f", "kn_f"), ("calf_f", "kn_f", "an_f")]
    meta = {"foreshorten": fs, "hu": hu, "style": spec.get("style", "hero"), "build": spec.get("build", "heroine"), "facing": facing,
            "angles": A, "ground_y": ground, "planted": spec.get("planted", ["n", "f"]), "airborne": spec.get("airborne", False),
            "gesture": J["_gesture"].tolist() if "_gesture" in J else None, "bones": bones, "heads": heads, "yaw": YW}
    return {"joints": joints, "meta": meta}


# ===================================================================== limbs (asymmetric contours)
def _profile(kind, t, side):
    pr = PROFILES[kind][side]; xs = [p[0] for p in pr]; ys = [p[1] for p in pr]
    return np.interp(t, xs, ys)


def limb_polygon(a, b, kind, hu, lateral_ref, flex=0.0, scale=1.0, bumps=True, n=24):
    """asymmetric limb contour from joint a to b. lateral_ref: a point on the MEDIAL side (torso centre) so the outer
    (lateral) profile goes away from the body. flex 0..1 bulges the contracted (inner) side. Returns (polygon, outer
    contour points, inner contour points)."""
    a = np.asarray(a, float); b = np.asarray(b, float); d = b - a; Lb = float(np.hypot(*d))
    if Lb < 1e-6: return Point(a).buffer(0.2 * hu), [], []
    u = d / Lb; nrm = np.array([-u[1], u[0]])
    if np.dot(nrm, np.asarray(lateral_ref, float) - (a + b) / 2) > 0: nrm = -nrm       # nrm points LATERAL
    t = np.linspace(0, 1, n)
    wo = _profile(kind, t, "outer") * hu * scale; wi = _profile(kind, t, "inner") * hu * scale
    wi = wi * (1 + 0.15 * flex * np.sin(np.pi * np.clip(t * 1.3 - 0.1, 0, 1)))      # contracted side bunches
    wo = wo * (1 - 0.06 * flex * np.sin(np.pi * t))
    joint = 1 - 0.15 * (pen.smoothstep(0.82, 1.0, t))                                   # joints narrower than flesh
    wo, wi = wo * joint, wi * joint
    P = a[None] + d[None] * t[:, None]
    outer = P + nrm[None] * wo[:, None]; inner = P - nrm[None] * wi[:, None]
    if bumps and kind in JOINT_BUMPS:   # 3 small bumps on the outer contour near the far joint (humerus/ulna, patella/tibia)
        for k, tt in enumerate((0.84, 0.91, 0.97)):
            i = int(tt * (n - 1)); outer[i] = outer[i] + nrm * hu * scale * (0.022 + 0.008 * (k % 2))
    ring = np.vstack([outer, inner[::-1]])
    poly = Polygon(pen.catmull_rom([tuple(p) for p in ring], closed=True, samples=4, tension=0.5)).buffer(0)
    return poly, outer.tolist(), inner.tolist()


def torso_polygon(J, meta, bd):
    """ribcage + pelvis masses joined at a waist pinch, plus the trapezius slope to each shoulder"""
    hu = meta["hu"]; A = meta["angles"]
    def egg(cx, cy, rx, ry, blunt=0.14):   # body masses are eggs (one end blunter), never compass ellipses
        t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        return Polygon([(cx + rx * math.cos(a) * (1 + blunt * math.sin(a)), cy + ry * math.sin(a)) for a in t]).buffer(0)
    def mass(c, ang, rx, ry): return affinity.rotate(egg(c[0], c[1], rx, ry, -0.14), ang + 90, origin=tuple(c))
    neck, waist, pelvis = (np.asarray(J[k]) for k in ("neck", "waist", "pelvis"))
    rib_c = neck + (waist - neck) * 0.48
    rib = mass(rib_c, A["chest"], bd["rib"] * hu, 0.78 * np.hypot(*(waist - neck)) * 0.75)
    pel_c = pelvis + (waist - pelvis) * 0.05 + np.asarray([0, 0.08 * hu])
    pel = affinity.rotate(egg(pel_c[0], pel_c[1], bd["hip"] * hu, 0.52 * hu, 0.12), A["pelvis_tilt"], origin=tuple(pel_c))
    w_c = waist; waist_m = affinity.rotate(egg(w_c[0], w_c[1], bd["waist"] * hu, 0.3 * hu, 0.08), A["abdomen"] + 90, origin=tuple(w_c))
    trap = Polygon([tuple(neck + np.asarray([-bd["neck"] * hu * 1.2, -0.12 * hu])), J["sh_n"], tuple(rib_c), J["sh_f"],
                    tuple(neck + np.asarray([bd["neck"] * hu * 1.2, -0.12 * hu]))]).convex_hull
    def delt(sh, el, r):   # deltoid: an egg leaning down the upper arm (blunt end at the shoulder), not a compass circle
        sh, el = np.asarray(J[sh], float), np.asarray(J.get(el, J[sh]), float); d = el - sh
        ang = math.degrees(math.atan2(d[1], d[0])) if np.hypot(*d) > 1e-6 else 90.0
        c = sh + (d / (np.hypot(*d) or 1)) * r * 0.08
        return affinity.rotate(egg(c[0], c[1], r * 1.08, r * 0.96, 0.12), ang, origin=tuple(c))
    sh_balls = unary_union([delt("sh_n", "el_n", 0.32 * hu * bd["limb"] * bd.get("arm", 1.0)), delt("sh_f", "el_f", 0.29 * hu * bd["limb"] * bd.get("arm", 1.0))])   # deltoids scale with the build
    body = unary_union([rib, waist_m, pel, trap, sh_balls, unary_union([rib, waist_m]).convex_hull.buffer(-0.05 * hu),
                        unary_union([waist_m, pel]).convex_hull.buffer(-0.06 * hu)])
    r = 0.12 * hu
    body = body.buffer(r).buffer(-r)
    Y_ = meta.get("yaw")
    if Y_ and not is_back(Y_["pelvis"]):   # front pelvis: the lower edge is the V of the groin (hip point -> crotch -> hip point), never the round arc of a rear
        a_, c_, b_ = groin_points(J, meta, bd); dn = (np.asarray(J["pelvis"]) - np.asarray(J["waist"])); dn = dn / (np.hypot(*dn) or 1)
        big = 6 * hu; below = Polygon([tuple(np.asarray(a_) + (np.asarray(a_) - np.asarray(c_)) * 4), tuple(c_), tuple(np.asarray(b_) + (np.asarray(b_) - np.asarray(c_)) * 4),
                                       tuple(np.asarray(b_) + (np.asarray(b_) - np.asarray(c_)) * 4 + dn * big), tuple(np.asarray(a_) + (np.asarray(a_) - np.asarray(c_)) * 4 + dn * big)]).buffer(0)
        body = body.difference(below).buffer(0)
        if body.geom_type != "Polygon": body = max(body.geoms, key=lambda g: g.area)
    return body


def groin_points(J, meta, bd):
    """(near hip point, crotch, far hip point) of a front pelvis: the inguinal creases run hip point -> crotch"""
    hu = meta["hu"]; P_ = np.asarray(J["pelvis"], float); W_ = np.asarray(J["waist"], float); dn = (P_ - W_) / (np.hypot(*(P_ - W_)) or 1)
    Hn, Hf = np.asarray(J["hip_n"], float), np.asarray(J["hip_f"], float); ax = (Hn - Hf) / (np.hypot(*(Hn - Hf)) or 1)
    out_ = bd["limb"] * 0.46 * hu
    crotch = P_ + dn * 0.45 * hu + (Hn + Hf - 2 * P_) * 0.25      # TEMPLATES garments: crotch 0.45 hu below the pelvis joint
    return tuple(Hn + ax * out_ - dn * 0.12 * hu), tuple(crotch), tuple(Hf - ax * out_ - dn * 0.12 * hu)


def bust_shapes(J, meta, bd):
    if bd["bust"] <= 0: return None
    hu = meta["hu"]; neck, waist = np.asarray(J["neck"]), np.asarray(J["waist"])
    c = neck + (waist - neck) * 0.42
    cn = _u(meta["angles"]["chest"] + 90)
    def egg(cx, cy, rx, ry, blunt=0.18):   # heavier at the bottom: gravity, not a compass ellipse
        t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        return Polygon([(cx + rx * math.cos(a), cy + ry * math.sin(a) * (1 + blunt * math.sin(a))) for a in t]).buffer(0)
    shapes = [affinity.rotate(egg(*(c + cn * s * 0.3 * hu), bd["bust"] * hu * 2.2, bd["bust"] * hu * 1.8), meta["angles"]["chest"], origin=tuple(c + cn * s * 0.3 * hu))
              for s in (-1, 1)]
    return unary_union(shapes)


# ===================================================================== hands and feet
def fist(wr, direction_deg, hu, side=1, scale=1.0):
    """closed fist: box with a stepped knuckle arc, thumb wrapped over index/middle -> (shape, detail lines)"""
    w = 0.25 * hu * scale; L = 0.52 * hu * scale   # side view of a fist: about as tall as it is deep
    u = _u(direction_deg); n = np.array([-u[1], u[0]]) * side
    o = np.asarray(wr, float)
    k = [o + u * L * f + n * w * s for f, s in ((0.15, -1), (0.85, -1.05), (1.0, -0.6), (1.04, 0), (1.0, 0.6), (0.9, 1.0), (0.2, 1.0))]
    body = Polygon(pen.catmull_rom([tuple(p) for p in k], closed=True, samples=6, tension=0.45)).buffer(0)
    thumb = pen.tube([tuple(o + u * L * 0.25 + n * w * 0.9), tuple(o + u * L * 0.62 + n * w * 0.55), tuple(o + u * L * 0.72 - n * w * 0.05)],
                     [0.2 * hu * scale, 0.17 * hu * scale, 0.14 * hu * scale], round=0.5)[0]
    lines = []
    for s in (-0.5, 0.0, 0.5):   # finger splits on the knuckle face, stepping back toward the little finger
        a = o + u * L * (0.98 - 0.05 * abs(s + 0.5)) + n * w * s; lines.append([tuple(a - u * L * 0.18), tuple(a)])
    return unary_union([body, thumb]), lines, thumb


def foot(an, toe, hu, scale=1.0, wraps=3):
    """foot with a heel, an arch on the sole, an instep and a toe box (not a slipper) -> (shape, wrap band lines)"""
    a = np.asarray(an, float); t = np.asarray(toe, float); u = (t - a) / (np.hypot(*(t - a)) or 1); n = np.array([-u[1], u[0]])
    if n[1] < 0: n = -n                                   # n points DOWN toward the sole
    h = hu * scale
    pts = [a - u * 0.14 * h - n * 0.18 * h,               # back of the ankle
           a - u * 0.24 * h + n * 0.05 * h,               # heel
           a - u * 0.14 * h + n * 0.17 * h,               # heel pad
           a + u * 0.22 * h + n * 0.13 * h,               # arch lifts off the floor
           t - u * 0.2 * h + n * 0.17 * h,                # ball of the foot
           t + u * 0.04 * h + n * 0.09 * h,               # toe tip
           t - u * 0.02 * h - n * 0.06 * h,               # top of the toe box
           a + u * 0.38 * h - n * 0.12 * h,               # instep
           a + u * 0.1 * h - n * 0.22 * h]                # front of the ankle
    g = Polygon(pen.catmull_rom([tuple(p) for p in pts], closed=True, samples=8, tension=0.45)).buffer(0)
    lines = []
    for k in range(wraps):   # cloth wrap bands around the ankle/instep, following the foot's cross-section
        s = 0.02 + k * 0.16
        c = a + u * s * h; lines.append([tuple(c - n * 0.24 * h + u * 0.06 * h), tuple(c + u * 0.02 * h), tuple(c + n * 0.2 * h - u * 0.04 * h)])
    return g, lines


# ===================================================================== face (3D-ish head construction)
FACE_STYLE = {"anime": {"eye_y": 0.63, "eye_w": 0.27, "eye_h": 1.55, "lashes": True, "no_fold": True},
              "exaggerated": {"eye_y": 0.55, "eye_w": 1 / 3.6}, "simple": {"eye_y": 0.5, "eye_w": 0.25}, "real": {"eye_y": 0.46, "eye_w": 0.2}}
FACE_TYPE = {   # eye recipe + jaw
    "anime_fierce": {"lid_cover": 0.1, "tilt": 7, "iris_h": 0.92, "jaw": "anime", "mouth_w": 0.1, "lash": "upper", "smirk": 0.035},
    "heroine":  {"lid_cover": 0.12, "tilt": 6, "iris_h": 0.8, "jaw": "v", "mouth_w": 0.18, "lash": "upper"},
    "fierce":   {"lid_cover": 0.24, "tilt": 10, "iris_h": 0.75, "jaw": "v", "mouth_w": 0.18, "lash": "upper"},
    "cute":     {"lid_cover": 0.0, "tilt": 0, "iris_h": 0.92, "jaw": "round", "mouth_w": 0.14, "lash": "upper"},
    "hero_m":   {"lid_cover": 0.18, "tilt": 4, "iris_h": 0.7, "jaw": "square", "mouth_w": 0.25, "lash": "none"},
    "cool":     {"lid_cover": 0.28, "tilt": 8, "iris_h": 0.65, "jaw": "v", "mouth_w": 0.2, "lash": "none"},
    "elder":    {"lid_cover": 0.3, "tilt": -4, "iris_h": 0.6, "jaw": "square", "mouth_w": 0.24, "lash": "none"},
}


def project(p3, c, R, yaw, pitch, roll=0.0):
    """unit-head coords (x right, y down, z toward viewer) -> 2D, rotating yaw (about y) then pitch (about x)"""
    x, y, z = p3; cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    x, z = x * cy + z * sy, -x * sy + z * cy
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    y, z = y * cp - z * sp, y * sp + z * cp
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    x, y = x * cr - y * sr, x * sr + y * cr
    return (c[0] + x * R[0], c[1] + y * R[1]), z


def _smooth(pts, n=8, closed=False):
    return [tuple(q) for q in pen.catmull_rom([tuple(p) for p in pts], closed=closed, samples=n, tension=0.5)]


def _anime_eye(shapes, lines, anchors, zs, P, Z, surf, side, nm, x0, ey, by, ew, R, ty, sty, lside, roll=0.0):
    """the anime eye recipe, built ONCE in eye-local coords and mirrored, so both eyes match in size, height and tilt
    (the far eye is narrowed only by the head's own projection). u: inner corner -1 -> outer corner +1 (eye half-widths),
    v: eye half-heights, negative = up. Highlights follow the LIGHT, never the mirror."""
    hw = ew / 2; hh = sty["eye_hh"] if "eye_hh" in sty else ew * 0.36 * sty.get("eye_h", 1.0); tl = math.tan(math.radians(ty["tilt"]))
    def E(u, v): return P(*surf(x0 + side * u * hw, ey + v * hh - tl * u * hw * 0.9))
    def H(dx, v): return P(*surf(x0 + dx * hw, ey + v * hh - tl * side * dx * hw * 0.9))   # head-x offsets (for light-locked marks)
    upper = [(-1.0, 0.0), (-0.72, -0.66), (-0.25, -0.95), (0.3, -1.0), (0.75, -0.7), (1.0, -0.05)]
    lower = [(1.0, -0.05), (0.72, 0.5), (0.2, 0.68), (-0.4, 0.62), (-0.85, 0.36)]
    lid = _smooth([E(*q) for q in upper]); low = _smooth([E(*q) for q in lower])
    eye = Polygon(lid + low[1:]).buffer(0)
    hull = MultiPoint(lid + low[1:]).convex_hull
    if eye.area < 0.5 * hull.area: eye = hull          # near profile the lid curves fold over: the eye becomes the book's wedge
    shapes[f"eye_white_{nm}"] = eye
    ic = (0.0, 0.02); irx, iry = 0.58, 0.92
    # the iris is an UPRIGHT tall oval (head axes, not the tilted lid axes, or it shears into a slanted lozenge)
    o_ = np.asarray(H(0, 0)); su = np.hypot(*(np.asarray(H(0.5, 0)) - np.asarray(H(-0.5, 0)))); sv = np.hypot(*(np.asarray(H(0, 0.5)) - np.asarray(H(0, -0.5))))
    vd = np.array([-math.sin(math.radians(roll)), math.cos(math.radians(roll))]); ud = np.array([vd[1], -vd[0]])   # the face's own up/across, no pitch shear
    def S(du, dv): return tuple(o_ + ud * du * su + vd * dv * sv)
    ell = lambda cu, cv, rx, ry, n=36: Polygon([S(cu + rx * math.cos(a), cv + ry * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]).buffer(0)
    iris_full = ell(ic[0], ic[1], irx, iry); iris = iris_full.intersection(eye); shapes[f"iris_{nm}"] = iris
    # dark upper third (the lid's shadow) following the lid curve
    shade_edge = [E(u, v + 0.62) for u, v in upper]
    shapes[f"iris_top_{nm}"] = Polygon(lid + shade_edge[::-1]).buffer(0).intersection(iris)
    shapes[f"iris_glow_{nm}"] = iris.difference(affinity.translate(iris_full, *(np.asarray(S(0, -0.36)) - np.asarray(S(0, 0))))).buffer(0)   # light lower crescent
    shapes[f"pupil_{nm}"] = ell(0.0, 0.06, 0.25, 0.42, 24).intersection(eye)
    shapes[f"iris_ring_{nm}"] = iris_full.difference(ell(ic[0], ic[1], irx * 0.86, iry * 0.9)).intersection(eye)   # coloured outline, not black
    # lash MASS: thin at the inner corner, thick at the outer corner, two flicks
    th = [0.05, 0.16, 0.24, 0.34, 0.5, 0.62]
    top = [E(u, v - t) for (u, v), t in zip(upper, th)]
    flick1 = [E(0.96, -0.24), E(1.5, -0.42), E(1.1, -0.8)]
    flick2 = [E(0.98, -0.8), E(1.34, -1.2), E(0.78, -1.1)]
    mass = Polygon(lid + [flick1[1]] + _smooth(top)[::-1]).buffer(0)
    shapes[f"lash_{nm}"] = unary_union([mass, Polygon(flick1).buffer(0), Polygon(flick2).buffer(0)]).buffer(0.02).buffer(-0.02)
    lines[f"lash_lo_{nm}"] = [E(-0.35, 0.7), E(0.2, 0.74), E(0.62, 0.5)]           # thin lower lash; the gap before the outer corner
    lines[f"lid_in_{nm}"] = [E(-1.0, 0.0), E(-0.9, 0.2)]                            # tiny inner-corner tick
    # highlights locked to the light (upper left when the light is on the left), same place in both eyes
    hx = 0.22 * lside
    big = Polygon([S(hx - 0.25, -0.8), S(hx + 0.22, -0.82), S(hx + 0.24, -0.12), S(hx - 0.22, -0.1)]).buffer(0)
    rr = 0.35 * min(big.bounds[2] - big.bounds[0], big.bounds[3] - big.bounds[1])
    shapes[f"eye_hi_{nm}"] = big.buffer(-rr).buffer(rr, quad_segs=6)   # soft-cornered (rounded box)
    shapes[f"eye_hi2_{nm}"] = Point(S(-hx * 1.2, 0.42)).buffer(hw * R[0] * 0.075)
    shapes[f"blush_{nm}"] = pen.ellipse(*P(*surf(x0 * 1.05, ey + 0.22)), ew * R[0] * 0.5, ew * R[0] * 0.16)
    lines[f"brow_{nm}"] = [P(*surf(x0 - hw * 0.85 * side, by + 0.07)), P(*surf(x0 + hw * 0.25 * side, by - 0.02)), P(*surf(x0 + hw * 1.3 * side, by + 0.05))]
    anchors[f"eye_{nm}"] = S(*ic); zs[nm] = Z(*surf(x0, ey))


def head_ring(jaw):
    """the head outline on the unit head (x -1..1 width, y -1 crown .. 1 chin): cranium + the jaw type's taper"""
    ring = []
    for a in np.linspace(0, 2 * math.pi, 72, endpoint=False):
        x, y = math.cos(a), math.sin(a)
        if y > 0.15:   # lower face: taper toward the chin
            k = (y - 0.15) / 0.85
            taper = {"v": 1 - 0.62 * k ** 1.25, "round": 1 - 0.38 * k ** 2, "square": 1 - 0.25 * k ** 3 if k < 0.85 else 0.72 - (k - 0.85) * 2.5,
                     "egg": 1 - 0.5 * k ** 1.6,
                     "anime": (1 - 0.1 * k) * (1 - 0.82 * pen.smoothstep(0.15, 1.0, k) ** 1.15) + 0.04 * (1 - k)}[jaw]   # soft cheek -> narrow V chin, no straight run
            x *= taper
        ring.append((x, y))
    return ring


def jaw_half_width(jaw, y):
    """half width of the head outline at unit height y (for jaw corners / mouth-inside-the-V tests)"""
    if y <= 0.15: return math.sqrt(max(0.0, 1 - y * y))
    k = (y - 0.15) / 0.85; x = math.sqrt(max(0.0, 1 - y * y))
    return x * {"v": 1 - 0.62 * k ** 1.25, "round": 1 - 0.38 * k ** 2, "square": 1 - 0.25 * k ** 3 if k < 0.85 else 0.72 - (k - 0.85) * 2.5,
                "egg": 1 - 0.5 * k ** 1.6, "anime": (1 - 0.1 * k) * (1 - 0.82 * pen.smoothstep(0.15, 1.0, k) ** 1.15) + 0.04 * (1 - k)}[jaw]


def face(spec):
    """-> dict(shapes={name: geom}, lines={name: [points]}, anchors={name: (x, y)}, meta). Head height = hu (crown->chin).
    Coordinates on the unit head: x in [-1, 1] (width), y in [-1, 1] (crown -> chin), z toward the viewer."""
    c = np.asarray(spec["at"], float); hu = float(spec["hu"]); yaw = float(spec.get("yaw", 0)); pitch = float(spec.get("pitch", 0))
    roll = float(spec.get("roll", 0))
    sty = FACE_STYLE[spec.get("style", "simple")]; ty = dict(FACE_TYPE[spec.get("type", "heroine")]); ty.update(spec.get("eye", {}))
    R = ((spec.get("geom") or {}).get("wh", 0.78) / 2 * hu, 0.5 * hu)   # half width / half height of the head (skull W/H from the template)
    P = lambda x, y, z: project((x, y, z), c, R, yaw, pitch, roll)[0]
    Z = lambda x, y, z: project((x, y, z), c, R, yaw, pitch, roll)[1]
    def surf(x, y):   # a point on the front of the head ellipsoid (z from the sphere, flattened front plane)
        z = math.sqrt(max(0.0, 1 - x * x - (y * 0.85) ** 2)) * 0.95; return (x, y, z)
    G = spec.get("geom") or {}                    # placed ON a construct_head: the template's lines win over the style table
    if G: sty = dict(sty, **{k: G[k] for k in ("eye_y", "eye_w", "eye_h", "eye_hh") if k in G})
    if G.get("jaw"): ty["jaw"] = G["jaw"]
    if G.get("mouth_w"): ty["mouth_w"] = G["mouth_w"]
    if G.get("tilt") is not None: ty["tilt"] = G["tilt"]
    ey = sty["eye_y"] * 2 - 1                     # eye line in unit coords (crown = -1)
    by = ey - 0.21 if spec.get("style") != "anime" else ey - sty["eye_w"] * 2 * 0.36 * sty.get("eye_h", 1.0) * 1.05 - 0.07
    chin_y = 1.0; ny = (by + chin_y) / 2 + (0.06 if spec.get("style") == "exaggerated" else 0.0)
    my = ny + (chin_y - ny) / 3
    if spec.get("style") == "anime": ny, my = ey + (chin_y - ey) * 0.44, ey + (chin_y - ey) * 0.7   # small features low in a short lower face
    if "brow_y" in G: by = G["brow_y"] * 2 - 1
    if "nose_y" in G: ny = G["nose_y"] * 2 - 1
    if "mouth_y" in G: my = G["mouth_y"] * 2 - 1
    ny += (spec.get("offsets") or {}).get("nose", (0, 0))[1]; my += (spec.get("offsets") or {}).get("mouth", (0, 0))[1]
    ew = sty["eye_w"] * 2                         # eye width in unit x (head width = 2)
    ex = ew * (0.9 if spec.get("style") == "anime" else 1.0)   # eye centre offset from the centre line (about one eye width apart)
    if "eye_x" in G: ex = G["eye_x"]
    off = spec.get("offsets") or {}                # deliberate deviations from the template (expressions / planted test defects)
    # skull + jaw outline (front-facing shape modulated by the jaw type, then rotated)
    jaw = ty["jaw"]; ring = head_ring(jaw)
    pts = [P(x, y, math.sqrt(max(0, 1 - x * x - y * y)) * 0.3) for x, y in ring]
    head = Polygon(pts).buffer(0)
    if spec.get("geom") or spec.get("cranium"):   # book construction: the cranium is a SPHERE (its outline stays a circle as the head
        cc = P(0, -0.22, 0)                         # turns) and the jaw ring turns with the face
        cran = affinity.scale(Point(cc).buffer(R[0], quad_segs=24), 1.0, 1.0)
        vd = np.array([-math.sin(math.radians(roll)), math.cos(math.radians(roll))]); ud = np.array([vd[1], -vd[0]])
        cut0 = np.asarray(P(0, 0.35, 0)); big = 4 * R[1]   # keep the cranium above the cheekbones (screen space, along the head's own axis)
        upper = Polygon([tuple(cut0 - ud * big), tuple(cut0 + ud * big), tuple(cut0 + ud * big - vd * big), tuple(cut0 - ud * big - vd * big)])
        head = unary_union([head, cran.intersection(upper)]).buffer(0.01 * R[0]).buffer(-0.01 * R[0])
    shapes = {"head": head}; lines = {}; anchors = {}; zs = {}
    facing = -1 if yaw < 0 else 1
    for side, nm in ((-1, "l"), (1, "r")):
        x0 = side * ex; far = (side == facing) and abs(yaw) > 8
        if abs(yaw) > 60 and far: continue
        if spec.get("style") == "anime":
            o_ = off.get(f"eye_{nm}", (0.0, 0.0))
            _anime_eye(shapes, lines, anchors, zs, P, Z, surf, side, nm, x0 + o_[0], ey + o_[1], by + o_[1], ew, R, ty, sty, spec.get("light_side", -1), roll)
            continue
        tilt = math.radians(ty["tilt"]) * (-side)
        # polygonal eye with corners: inner corner, top-inner, top-outer peak, outer corner, bottom
        hw, hh = ew / 2, ew * 0.36 * (1.2 if spec.get("style") == "exaggerated" else sty.get("eye_h", 1.0))
        def E(px, py): return P(*surf(x0 + px * math.cos(tilt) * side - py * math.sin(tilt), ey + py + px * math.sin(tilt) * side * 0 - px * math.sin(tilt)))
        eye_pts = [E(-hw * side, 0.02), E(-hw * 0.45 * side, -hh * 0.95), E(hw * 0.35 * side, -hh * 1.05), E(hw * side, -hh * 0.25),
                   E(hw * 0.75 * side, hh * 0.35), E(-hw * 0.1 * side, hh * 0.55)]
        eye = Polygon(eye_pts).buffer(0)
        shapes[f"eye_white_{nm}"] = eye
        ic = E(0.05 * hw * side, 0.03 * hh); irw = hw * 0.62; irh = hh * ty["iris_h"] * 1.25
        iris = Polygon([E(0.05 * hw * side + irw * math.cos(a), 0.03 * hh + irh * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 28)]).buffer(0).intersection(eye)
        shapes[f"iris_{nm}"] = iris
        pup = Polygon([E(0.05 * hw * side + irw * 0.42 * math.cos(a), 0.05 * hh + irh * 0.5 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 20)]).buffer(0).intersection(eye)
        shapes[f"pupil_{nm}"] = pup
        # the upper lid covers the top of the iris (attitude) and casts a shadow band onto it
        cover = ty["lid_cover"]
        lid_sh = Polygon([E(-hw * side * 1.2, -hh * 1.5), E(hw * side * 1.2, -hh * 1.5), E(hw * side * 1.2, -hh * (1.0 - 2 * cover) + hh * 0.3),
                          E(-hw * side * 1.2, -hh * (1.0 - 2 * cover) + hh * 0.3)]).buffer(0).intersection(eye)
        shapes[f"lid_shadow_{nm}"] = lid_sh
        if sty.get("lashes"):   # anime eye: a dark upper lash MASS thickening to a flick at the outer corner, iris gradient
            up = eye_pts[:4]; th = [0.1, 0.16, 0.26, 0.34]
            top = [E(*_off) for _off in ((-hw * side, 0.02 - hh * 0.1), (-hw * 0.45 * side, -hh * (0.95 + th[1])), (hw * 0.35 * side, -hh * (1.05 + th[2])),
                                          (hw * side * 1.08, -hh * (0.25 + th[3])))]
            flick = [E(hw * side * 1.45, -hh * 0.62), E(hw * side * 1.18, -hh * 0.12)]
            shapes[f"lash_{nm}"] = Polygon(up + flick[::-1][:1] + [flick[0]] + top[::-1]).buffer(0)
            shapes[f"iris_top_{nm}"] = Polygon([E(-hw * 1.2, -hh * 1.6), E(hw * 1.2, -hh * 1.6), E(hw * 1.2, -hh * 0.05), E(-hw * 1.2, -hh * 0.05)]).buffer(0).intersection(iris)
            lines[f"lash_lo_{nm}"] = [E(hw * side * 0.15, hh * 0.62), E(hw * side * 0.6, hh * 0.5), E(hw * side * 0.95, hh * 0.22)]
        ring = Polygon([E(0.05 * hw * side + irw * 0.98 * math.cos(a), 0.03 * hh + irh * 0.98 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 28)]).buffer(0)
        inner_ = Polygon([E(0.05 * hw * side + irw * 0.72 * math.cos(a), 0.06 * hh + irh * 0.68 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 28)]).buffer(0)
        shapes[f"iris_ring_{nm}"] = ring.difference(inner_).intersection(eye)          # darker limbal ring = depth
        shapes[f"iris_glow_{nm}"] = pen.ellipse(*E(0.05 * hw * side, 0.45 * hh), irw * R[0] * 0.55, irh * R[1] * 0.28).intersection(iris)  # lit lower iris
        shapes[f"blush_{nm}"] = pen.ellipse(*P(*surf(x0 * 1.15, ey + 0.2)), ew * R[0] * 0.55, ew * R[0] * 0.22)
        lines[f"lash_{nm}"] = [E(hw * side * 0.95, -hh * 0.35), E(hw * side * 1.3, -hh * 0.75), E(hw * side * 1.42, -hh * 0.95)]
        shapes[f"eye_hi_{nm}"] = pen.ellipse(*E(-0.18 * hw * side, -0.35 * hh), hw * R[0] * 0.2, hw * R[0] * 0.17)
        shapes[f"eye_hi2_{nm}"] = pen.ellipse(*E(0.3 * hw * side, 0.35 * hh), hw * R[0] * 0.09, hw * R[0] * 0.08)
        lines[f"lid_up_{nm}"] = eye_pts[:4] + [E(hw * side * 1.18, -hh * 0.05)]        # heavy upper lid with a flick out
        lines[f"lid_lo_{nm}"] = [eye_pts[4], eye_pts[5], eye_pts[0]]       # the lids meet at the inner corner
        if not sty.get("no_fold"): lines[f"fold_{nm}"] = [E(-hw * 0.3 * side, -hh * 1.45), E(hw * 0.45 * side, -hh * 1.55), E(hw * 0.95 * side, -hh * 0.9)]
        lines[f"brow_{nm}"] = [P(*surf(x0 - hw * 0.9 * side, by + 0.03)), P(*surf(x0 + hw * 0.1 * side, by - 0.05)), P(*surf(x0 + hw * 1.15 * side, by + 0.02))]
        anchors[f"eye_{nm}"] = ic; zs[nm] = Z(*surf(x0, ey))
    # nose: a tick on the shadow side + small shadow triangle
    lside = spec.get("light_side", -1)
    if spec.get("style") == "anime":   # nose = a short tick + a small wedge; small smirk; cel shadow down the far cheek
        nx = (spec.get("offsets") or {}).get("nose", (0, 0))[0]
        nb = P(*surf(nx, ny)); lines["nose"] = [P(*surf(nx + 0.035 * -lside, ny - 0.07)), P(*surf(nx + 0.045 * -lside, ny))]
        shapes["nose_shadow"] = Polygon([P(*surf(nx, ny + 0.01)), P(*surf(nx + 0.07 * -lside, ny - 0.04)), P(*surf(nx + 0.06 * -lside, ny + 0.03))]).buffer(0)
        mw = ty["mouth_w"]; sm = ty.get("smirk", 0.03)
        lines["mouth"] = [P(*surf(-mw, my - 0.005)), P(*surf(-mw * 0.2, my + 0.012)), P(*surf(mw * 0.5, my + 0.004)), P(*surf(mw * 1.05, my - sm))]
        shapes["lip_hi"] = pen.ellipse(*P(*surf(0.01, my + 0.05)), mw * R[0] * 0.18, mw * R[0] * 0.05)
        sh_dx = -facing * 0.16 * R[0]   # the FAR cheek turns away: a crisp crescent down that side
        low = Polygon([P(-1.3, ey - 0.12, 0.0), P(1.3, ey - 0.12, 0.0), P(1.3, 1.3, 0.0), P(-1.3, 1.3, 0.0)]).buffer(0)   # cheek + jaw only (the crown is hair)
        if abs(yaw) > 8: shapes["cheek_shadow"] = head.difference(affinity.translate(head, sh_dx, -0.04 * R[1])).intersection(low)
        for side, nm in ((-1, "l"), (1, "r")):
            e3 = (side * 0.97, (by + ny) / 2, 0.05); p_, z_ = project(e3, c, R, yaw, pitch, roll)
            if z_ > -0.15: anchors[f"ear_{nm}"] = p_
        anchors.update({"brow_c": P(*surf(0, by)), "nose": nb, "mouth_c": P(*surf(0, my)), "chin": P(0, 1.0, 0.25),
                        "crown": P(0, -1.0, 0.0), "centre_top": P(*surf(0, -0.7))})
        ch = np.asarray(P(0, 1.0, 0.25))
        shapes["neck_shadow"] = Polygon([tuple(ch + [-0.5 * R[0], -0.3 * R[1]]), tuple(ch + [0.5 * R[0], -0.3 * R[1]]),
                                         tuple(ch + [0.36 * R[0], 0.45 * R[1]]), tuple(ch + [-0.36 * R[0], 0.45 * R[1]])]).buffer(0)
        lines["centre_line"] = [P(*surf(0, y)) for y in np.linspace(-0.85, 0.95, 9)]
        lines["eye_line"] = [P(*surf(x, ey)) for x in np.linspace(-0.95, 0.95, 9)]
        hb = head.buffer(0.02 * R[0])
        for k_ in list(shapes):
            if k_.startswith(("eye_white", "iris", "pupil", "eye_hi", "lash_", "blush")): shapes[k_] = shapes[k_].intersection(hb)
        return {"shapes": shapes, "lines": lines, "anchors": {k: (float(v[0]), float(v[1])) for k, v in anchors.items()},
                "meta": {"eye_y": ey, "yaw": yaw, "pitch": pitch, "R": R}}
    nb = P(*surf(0.0, ny)); lines["nose"] = [P(*surf(0.02 * -lside, ny - 0.16)), P(*surf(0.06 * -lside, ny - 0.03)), nb]
    shapes["nose_shadow"] = Polygon([nb, P(*surf(0.11 * -lside, ny - 0.02)), P(*surf(0.12 * -lside, ny + 0.04))]).buffer(0)
    mw = ty["mouth_w"]
    lines["mouth"] = [P(*surf(-mw, my)), P(*surf(-mw * 0.3, my + 0.012)), P(*surf(0, my + 0.004)), P(*surf(mw * 0.3, my + 0.012)), P(*surf(mw, my - 0.006))]
    shapes["lip_lower"] = Polygon([P(*surf(-mw * 0.62, my + 0.03)), P(*surf(0, my + 0.025)), P(*surf(mw * 0.62, my + 0.03)),
                                   P(*surf(mw * 0.35, my + 0.085)), P(*surf(-mw * 0.35, my + 0.085))]).buffer(0)
    shapes["lip_hi"] = pen.ellipse(*P(*surf(0.04, my + 0.05)), mw * R[0] * 0.22, mw * R[0] * 0.07)
    shapes["nose_hi"] = pen.ellipse(*P(*surf(-0.03 * -lside, ny - 0.05)), R[0] * 0.035, R[1] * 0.02)
    lines["lip_shade"] = [P(*surf(-mw * 0.35, my + 0.12)), P(*surf(0, my + 0.135)), P(*surf(mw * 0.35, my + 0.12))]
    # ears between brow and nose bottom, behind the centre of the side of the head
    for side, nm in ((-1, "l"), (1, "r")):
        e3 = (side * 0.97, (by + ny) / 2, 0.05)
        p, z = project(e3, c, R, yaw, pitch, roll)
        if z > -0.15: anchors[f"ear_{nm}"] = p
    anchors.update({"brow_c": P(*surf(0, by)), "nose": nb, "mouth_c": P(*surf(0, my)), "chin": P(0, 1.0, 0.25),
                    "crown": P(0, -1.0, 0.0), "centre_top": P(*surf(0, -0.7))})
    lines["centre_line"] = [P(*surf(0, y)) for y in np.linspace(-0.85, 0.95, 9)]
    lines["eye_line"] = [P(*surf(x, ey)) for x in np.linspace(-0.95, 0.95, 9)]
    # neck shadow wedge under the jaw (light from above)
    ch = np.asarray(P(0, 1.0, 0.25))
    shapes["neck_shadow"] = Polygon([tuple(ch + [-0.42 * R[0], -0.35 * R[1]]), tuple(ch + [0.42 * R[0], -0.35 * R[1]]),
                                     tuple(ch + [0.3 * R[0], 0.35 * R[1]]), tuple(ch + [-0.3 * R[0], 0.35 * R[1]])]).buffer(0)
    return {"shapes": shapes, "lines": lines, "anchors": {k: (float(v[0]), float(v[1])) for k, v in anchors.items()},
            "meta": {"eye_y": ey, "yaw": yaw, "pitch": pitch, "R": R}}


# ===================================================================== hair (outline first, then tufts)
def _unround(g, toward=None, amp=0.07):
    """hair volume is never a compass circle (CURVE_CIRCULAR): swell it toward the part/crown, flatten the far side"""
    if g.is_empty or g.geom_type != "Polygon": return g
    c = np.asarray(g.centroid.coords[0]); P = np.asarray(g.exterior.coords)
    th0 = math.atan2(toward[1] - c[1], toward[0] - c[0]) if toward is not None else -math.pi * 0.6
    v = P - c; th = np.arctan2(v[:, 1], v[:, 0])
    k = 1 + amp * np.cos(th - th0) + amp * 0.6 * np.cos(2 * (th - th0) + 0.7) + amp * 0.35 * np.cos(3 * (th - th0))
    Q = c + v * k[:, None]
    for dth in (-0.55, 0.6):   # two flats either side of the crown (Speed: a straight passage in every long curve)
        u = np.array([math.cos(th0 + dth), math.sin(th0 + dth)]); pr = (Q - c) @ u; cap = pr.max() * 0.965
        Q = Q - np.maximum(pr - cap, 0)[:, None] * u[None]
    return Polygon(Q).buffer(0)


def _bez(a, b, c, n=16):
    t = np.linspace(0, 1, n)[:, None]; return (1 - t) ** 2 * a + 2 * (1 - t) * t * b + t * t * c


def hair_lock(path, w, bend=0.0, taper=1.6, tip_kink=0.0, gather=0.0):
    """one anime lock: TWO converging curves from a root of width 2w to a sharp tip (never a blob). path: [root, tip] or
    [root, ..., tip] centreline; bend curves a 2-point lock sideways (fraction of its length). -> (polygon, [edge_a, edge_b])"""
    P = np.asarray(path, float)
    if len(P) == 2:
        d = P[1] - P[0]; nrm = np.array([-d[1], d[0]]) / (np.hypot(*d) or 1)
        P = _bez(P[0], P[0] + d * 0.5 + nrm * np.hypot(*d) * bend, P[1], 20)
    else: P = np.asarray(pen.catmull_rom([tuple(p) for p in P], samples=8, tension=0.5), float)
    seg = np.diff(P, axis=0); L = np.r_[0, np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))]; u = L / (L[-1] or 1)
    tg = np.gradient(P, axis=0); tg /= (np.hypot(tg[:, 0], tg[:, 1])[:, None] + 1e-9); nr = np.c_[-tg[:, 1], tg[:, 0]]
    half = w * (1 - u) ** (1 / taper) * (1 + 0.25 * np.sin(np.pi * np.clip(u * 1.6, 0, 1)))   # swells a little, then converges to the point
    if gather: half *= (1 - gather) + gather * pen.smoothstep(0.0, 0.22, u)   # gathered at a tie, then fanning out
    half[-1] = 0.0
    a = P + nr * half[:, None]; b = P - nr * half[:, None]
    if tip_kink: a[-3:] += nr[-3:] * tip_kink * w   # a slightly hooked tip
    poly = Polygon(np.vstack([a, b[::-1]])).buffer(0)
    return poly, [a.tolist(), b.tolist()]


def angel_ring(c, rx, ry, w, rotate=0.0, n=5, gap=0.18, seed=7, span=(200, 340)):
    """broken angel-ring: n dashes along the crown ellipse, each a tapered crescent of varying width -> (ring, core)"""
    rng = np.random.default_rng(seed); a0, a1 = span; step = (a1 - a0) / n; ring, core = [], []
    for k in range(n):
        s0 = a0 + step * k + rng.uniform(0, gap * step * 0.5); s1 = a0 + step * (k + 1) - rng.uniform(gap * step * 0.5, gap * step)
        t = np.radians(np.linspace(s0, s1, 18)); uu = np.linspace(0, 1, 18); ww = w * rng.uniform(0.6, 1.25) * np.sin(np.pi * uu) ** 0.6
        wob = 1 + 0.03 * np.sin(uu * np.pi * 2 + k)
        out = np.c_[rx * wob * np.cos(t), ry * wob * np.sin(t)]; inn = np.c_[(rx - ww) * np.cos(t), (ry - ww) * np.sin(t)]
        g = affinity.rotate(affinity.translate(Polygon(np.vstack([out, inn[::-1]])).buffer(0), *c), rotate, origin=tuple(c))
        ring.append(g)
        cin = np.c_[(rx - ww * 0.35) * np.cos(t), (ry - ww * 0.35) * np.sin(t)]; cout = np.c_[(rx - ww * 0.65) * np.cos(t), (ry - ww * 0.65) * np.sin(t)]
        core.append(affinity.rotate(affinity.translate(Polygon(np.vstack([cin[3:-3], cout[3:-3][::-1]])).buffer(0), *c), rotate, origin=tuple(c)))
    return unary_union(ring), unary_union(core)


def hair(spec, skull):
    """spec: {"mass": [[x,y]...] style silhouette (added to the skull offset), "part": [x,y], "volume": 0.12 (hu),
    "hu", "locks": [[pts], ...] lock centrelines (from the parting/flow), "tufts": 9 (cusps along the free edge),
    "face_window": [[x,y]...] (cut out where the face shows)} -> (mass geom, lock lines, tuft tip points)"""
    hu = spec["hu"]; vol = float(spec.get("volume", 0.12)) * hu
    base = _unround(skull.buffer(vol, quad_segs=12), spec.get("part"))
    mass = base
    if spec.get("mass"):   # the style mass is drawn as a smooth flowing outline (never a polygon with corners)
        sm = Polygon(pen.catmull_rom([tuple(p) for p in spec["mass"]], closed=True, samples=10, tension=spec.get("tension", 0.5))).buffer(0)
        mass = unary_union([base, sm])
    if spec.get("face_window"): mass = mass.difference(Polygon(spec["face_window"]).buffer(0))
    mass = mass.buffer(0.04 * hu).buffer(-0.04 * hu)
    extra = {}
    edges = []
    for b in (spec.get("bangs", []) or []) + (spec.get("clumps", []) or []):   # anime locks: two converging curves, sharp tip
        path = b.get("path") or [b["root"], b["tip"]]
        g, ed = hair_lock(path, float(b.get("w", 0.16 * hu)), float(b.get("bend", 0.15)), float(b.get("taper", 1.6)), float(b.get("kink", 0.0)), float(b.get("gather", 0.0)))
        mass = unary_union([mass, g]); edges += [e for e, keep in zip(ed, b.get("edges", [True, True])) if keep]
    for b in spec.get("spikes", []) or []:   # pointed clumps breaking the silhouette
        r0, t0 = np.asarray(b["root"], float), np.asarray(b["tip"], float); w = float(b.get("w", 0.12 * hu)); d = t0 - r0
        nrm = np.array([-d[1], d[0]]) / (np.hypot(*d) or 1)
        mass = unary_union([mass, Polygon([tuple(r0 - nrm * w), tuple(r0 + d * 0.6 + nrm * w * 0.15), tuple(t0), tuple(r0 + nrm * w)]).buffer(0)])
    if spec.get("angel_ring") and spec["angel_ring"].get("broken"):   # broken band of dashes + brighter core + underside shadow
        a = spec["angel_ring"]; c = np.asarray(a["c"], float); rx, ry = a["r"]; bw = float(a.get("w", 0.1 * hu))
        ring_, core_ = angel_ring(c, rx, ry, bw, a.get("rotate", 0.0), int(a.get("n", 5)), seed=int(a.get("seed", 7)), span=tuple(a.get("span", (200, 340))))
        extra["angel_ring"] = ring_; extra["angel_core"] = core_
        sh = angel_ring(c, rx - bw * 1.1, ry - bw * 1.1, bw * 0.9, a.get("rotate", 0.0), int(a.get("n", 5)), seed=int(a.get("seed", 7)) + 1, span=tuple(a.get("span", (200, 340))))[0]
        extra["ring_shadow"] = sh
    elif spec.get("angel_ring"):   # glossy highlight band across the crown with a jagged lower edge
        a = spec["angel_ring"]; c = np.asarray(a["c"], float); rx, ry = a["r"]; bw = float(a.get("w", 0.1 * hu)); ang = a.get("rotate", 0.0)
        outer = pen.ellipse(c[0], c[1], rx, ry, rotate=ang); inner = pen.ellipse(c[0], c[1] + bw * 0.2, rx - bw, ry - bw, rotate=ang)
        band = outer.difference(inner)
        cut = Polygon([(c[0] - rx * 2, c[1]), (c[0] + rx * 2, c[1]), (c[0] + rx * 2, c[1] - ry * 3), (c[0] - rx * 2, c[1] - ry * 3)])
        teeth = [Polygon([(c[0] + x - bw * 0.35, c[1] - ry * 0.05), (c[0] + x, c[1] - ry * 0.05 - bw * 1.1), (c[0] + x + bw * 0.35, c[1] - ry * 0.05)]) for x in np.linspace(-rx * 0.8, rx * 0.8, 7)]
        extra["angel_ring"] = band.intersection(cut).difference(unary_union(teeth))
    # tufts: notch the free edge into pointed cusps (hair reads as locks, not a helmet)
    tips = []
    n = int(spec.get("tufts", 9))
    if n and mass.geom_type == "Polygon":
        ring = LineString(mass.exterior.coords); Lr = ring.length; cut = []
        rng = np.random.default_rng(spec.get("seed", 5))
        for k in range(n):
            s = (k + 0.5 + rng.uniform(-0.2, 0.2)) / n * Lr
            p = ring.interpolate(s); q = ring.interpolate(min(Lr, s + 1.0)); tng = np.array([q.x - p.x, q.y - p.y]); tng /= (np.hypot(*tng) or 1)
            inward = np.array([tng[1], -tng[0]])
            if not mass.contains(Point(p.x + inward[0] * 1.5, p.y + inward[1] * 1.5)): inward = -inward
            dep = rng.uniform(0.12, 0.22) * hu; wid = rng.uniform(0.1, 0.18) * hu
            if spec.get("tuft_zone") and not Polygon(spec["tuft_zone"]).contains(Point(p.x, p.y)): continue
            a = np.array([p.x, p.y]) - tng * wid; b = np.array([p.x, p.y]) + tng * wid; v = np.array([p.x, p.y]) + inward * dep
            notch = Polygon([tuple(a - inward * 0.5), tuple(v), tuple(b - inward * 0.5)]).buffer(0)
            trial = mass.difference(notch)
            if len(pen._polys(trial)) > len(pen._polys(mass)): continue        # a tuft never splits the mass apart
            mass = trial; tips.append((tuple(a), tuple(b)))
        mass = mass.buffer(0.01)
    for k_ in ("angel_ring", "angel_core", "ring_shadow"):
        if k_ in extra: extra[k_] = extra[k_].intersection(mass.buffer(-0.6))
    extra["lock_edges"] = edges
    if spec.get("bangs"):   # crisp cel shadow cast by the bangs onto the forehead: a thin strip following the hair edge
        extra["bang_shadow"] = affinity.translate(mass, 0.015 * hu, 0.06 * hu).intersection(skull).difference(mass)
    spec["_extra"] = extra
    return mass, spec.get("locks", []), tips


# ===================================================================== folds (from the doll)
_LAST_PEAKS = []


def folds_for(J, meta, garment, pins, cloth="soft", seed=3):
    """fold centrelines inside `garment` geometry. pins: joint names (el_n, kn_f...) or {"cinch": [[x,y],[x,y]]} or
    {"hem": [[x,y],[x,y]]}. Bending fan on the INNER side of a bent joint + pulling arcs outside; gathered rays from a
    cinch line; piled zig-zags along a hem."""
    rng = np.random.default_rng(seed); hu = meta["hu"]; out = []; kinds = []; _LAST_PEAKS.clear()
    nf = 4 if cloth == "soft" else 2
    parent = {"el_n": "sh_n", "el_f": "sh_f", "kn_n": "hip_n", "kn_f": "hip_f", "wr_n": "el_n", "wr_f": "el_f", "an_n": "kn_n", "an_f": "kn_f"}
    child = {"el_n": "wr_n", "el_f": "wr_f", "kn_n": "an_n", "kn_f": "an_f"}
    for pin in pins:
        if isinstance(pin, str):
            j = np.asarray(J[pin]); a = np.asarray(J[parent[pin]]); b = np.asarray(J[child[pin]])
            u1, u2 = (a - j) / np.hypot(*(a - j)), (b - j) / np.hypot(*(b - j))
            ang = math.degrees(math.acos(max(-1, min(1, float(u1 @ u2)))))
            inside = (u1 + u2); inside = inside / (np.hypot(*inside) or 1)
            if ang < 160:   # fold wedges on the CONCAVE side; count by joint angle (DATA/costumes: 1 at 130-160, ~1.8 at 100-130, ~2.3 below 100, max 4)
                n_w = 1 if ang >= 130 else (2 if ang >= 100 else (3 if rng.random() < 0.3 else 2))
                Lb = min(np.hypot(*(a - j)), np.hypot(*(b - j)))
                for w_ in range(min(4, n_w)):
                    pinch = j + inside * (0.14 - 0.1 * w_) * hu
                    for sgn in (-1, 1):
                        half = math.radians(22 + 4 * rng.uniform(-1, 1) - 3 * w_) * sgn
                        dv = -inside; dv = np.array([dv[0] * math.cos(half) - dv[1] * math.sin(half), dv[0] * math.sin(half) + dv[1] * math.cos(half)])
                        Lv = Lb * rng.uniform(0.25, 0.38) * (1 - 0.18 * w_); out.append([tuple(pinch), tuple(pinch + dv * Lv * 0.55), tuple(pinch + dv * Lv)]); kinds.append("v")
                if ang < 130 and cloth == "soft":   # one pulling line on the stretched outer side
                    c0 = j - inside * 0.22 * hu; tang = np.array([-inside[1], inside[0]])
                    out.append([tuple(c0 - tang * 0.25 * hu), tuple(c0 - inside * 0.05 * hu), tuple(c0 + tang * 0.25 * hu)]); kinds.append("pulling")
            else:   # nearly straight: one stretched line between tension points
                out.append([tuple(a + (j - a) * 0.6), tuple(j), tuple(j + (b - j) * 0.3)]); kinds.append("stretched")
        elif "pull" in pin:   # pull lines between two anchors, STOPPING at the form peak (never past it)
            A0 = np.asarray(J[pin["pull"][0]] if isinstance(pin["pull"][0], str) else pin["pull"][0], float)
            B0 = np.asarray(J[pin["pull"][1]] if isinstance(pin["pull"][1], str) else pin["pull"][1], float)
            peak = np.asarray(pin["peak"], float) if pin.get("peak") is not None else A0 + (B0 - A0) * 0.8
            d = (B0 - A0) / (np.hypot(*(B0 - A0)) or 1); nn = np.array([-d[1], d[0]]); stop = float(np.dot(peak - A0, d))
            for k in range(int(pin.get("n", 2))):
                off = (k - (pin.get("n", 2) - 1) / 2) * 0.12 * hu
                tilt_ = math.radians(np.clip(rng.normal(13, 6), 5, 30)) * (1 if k % 2 else -1)   # pull lines run 13 +- 6 deg off the limb axis (DATA/costumes, n=14) and end at the form peak
                e = A0 + nn * off + (d + nn * math.tan(tilt_)) * stop * rng.uniform(0.82, 0.97) * float(pin.get("overshoot", 1.0))   # overshoot only for fixtures
                out.append([tuple(A0 + nn * off), tuple((A0 + e) / 2 + nn * off * 0.7), tuple(e)]); kinds.append("pull")
                _LAST_PEAKS.append({"start": (A0 + nn * off).tolist(), "end": e.tolist(), "peak": peak.tolist(), "dir": d.tolist()})
        elif "cinch" in pin:   # gathered: rays radiating away from the band
            p0, p1 = np.asarray(pin["cinch"][0], float), np.asarray(pin["cinch"][1], float); tng = (p1 - p0) / np.hypot(*(p1 - p0))
            away = np.array([-tng[1], tng[0]]) * pin.get("side", 1)
            for k in range(nf + 1):
                s = p0 + (p1 - p0) * ((k + 0.5) / (nf + 1)) + tng * rng.uniform(-0.05, 0.05) * hu
                d = away + tng * rng.uniform(-0.35, 0.35); d /= np.hypot(*d); L = rng.uniform(0.25, 0.5) * hu
                out.append([tuple(s), tuple(s + d * L * 0.5 + tng * 0.03 * hu), tuple(s + d * L)]); kinds.append("gathered")
        elif "hem" in pin:     # piled: accordion zig-zags along a hem
            p0, p1 = np.asarray(pin["hem"][0], float), np.asarray(pin["hem"][1], float); up = np.asarray(pin.get("up", [0, -1]), float)
            for k in range(nf):
                s = p0 + (p1 - p0) * ((k + 0.5) / nf)
                out.append([tuple(s - up * 0.05 * hu), tuple(s + up * 0.2 * hu + (p1 - p0) * 0.06), tuple(s + up * 0.38 * hu - (p1 - p0) * 0.04)]); kinds.append("piled")
    clipped = []
    for pts, kd in zip(out, kinds):
        ln = LineString(pts).intersection(garment.buffer(-0.05 * hu))
        for seg in (getattr(ln, "geoms", None) or [ln]):
            if seg.geom_type == "LineString" and seg.length > 0.12 * hu: clipped.append((list(seg.coords), kd))
    return clipped


# ===================================================================== pose checks
def _seg_angle(J, a, b): return _ang(np.asarray(J[b]) - np.asarray(J[a]))


def pose_checks(J, meta, P):
    """append problems via P(code, where, detail, fix, sev, **kw) and return stats"""
    hu = meta["hu"]; probs = []; stats = {}
    def add(*a, **k): probs.append(P(*a, **k))
    # BALANCE: centre of mass (head : ribcage : pelvis = 1 : 3 : 3) over the support of the planted feet
    com = (np.asarray(J["head_c"]) * 1 + (np.asarray(J["neck"]) + np.asarray(J["waist"])) / 2 * 3 + np.asarray(J["pelvis"]) * 3) / 7
    feet = [s for s in meta.get("planted", ["n", "f"])]
    xs = [J[f"an_{s}"][0] for s in feet] + [J[f"toe_{s}"][0] for s in feet]
    if xs and not meta.get("airborne") and meta.get("rig") is None:   # a rig figure is balanced in 3D by checks/anatomy.py (RIG_BALANCE), including hands and seats
        lo, hi = min(xs), max(xs); out = max(lo - com[0], com[0] - hi, 0) / hu
        stats["balance_out_hu"] = round(out, 3); stats["com"] = [round(float(com[0]), 1), round(float(com[1]), 1)]
        if out > 0.4: add("BALANCE", f"com ({com[0]:.0f}, {com[1]:.0f})", f"centre of mass is {out:.2f} hu outside the feet: the figure falls/leans on air",
                          "move the pelvis over the standing foot, or widen the stance", "FAIL", at=[round(float(com[0]), 1), round(float(com[1]), 1)])
        elif out > 0.15: add("BALANCE", "com", f"centre of mass {out:.2f} hu outside the feet", "shift the hips toward the weight foot", "WARN")
    # CONTACT: planted soles on the ground line
    g = meta.get("ground_y")
    if g is not None and not meta.get("airborne") and meta.get("rig") is None:   # rig soles sit L['sole'] below the ankle: RIG_CONTACT
        for s in feet:
            low = max(J[f"an_{s}"][1], J[f"toe_{s}"][1]) + 0.12 * hu
            if abs(low - g) > 0.15 * hu:
                add("CONTACT", f"foot_{s}", f"planted foot sole is {low - g:+.1f} units off the ground line {g}",
                    "IK the ankle onto the ground (ik an_n/an_f) or mark the foot as not planted", "FAIL" if abs(low - g) > 0.4 * hu else "WARN")
    # CONTRAPPOSTO: shoulder line and hip line tilt in opposite directions by >= 4 degrees combined
    def tilt(a, b):
        v = np.asarray(J[b]) - np.asarray(J[a]); ang = _ang(v)
        if ang > 90: ang -= 180
        if ang < -90: ang += 180
        return ang
    ts, th = tilt("sh_f", "sh_n") if J["sh_f"][0] < J["sh_n"][0] else tilt("sh_n", "sh_f"), tilt("hip_f", "hip_n") if J["hip_f"][0] < J["hip_n"][0] else tilt("hip_n", "hip_f")
    stats["shoulder_tilt"] = round(ts, 1); stats["hip_tilt"] = round(th, 1)
    if not (ts * th < 0 and abs(ts - th) >= 4) and not meta.get("airborne") and meta.get("rig") is None:
        add("CONTRAPPOSTO", "shoulders/hips", f"shoulder line {ts:+.1f} deg and hip line {th:+.1f} deg do not counter-tilt",
            "tilt the pelvis down toward the free leg and the shoulders the other way (pelvis_tilt / chest angle)", "WARN")
    # SYMMETRY_STIFF: left/right limbs mirror each other ('paper doll')
    A = meta["angles"]; same = 0
    for a, b in (("arm_near_upper", "arm_far_upper"), ("arm_near_lower", "arm_far_lower"), ("leg_near_upper", "leg_far_upper"), ("leg_near_lower", "leg_far_lower")):
        m = (180 - A[b]) % 360; d = abs(((A[a] - m) + 180) % 360 - 180)
        if d < 3: same += 1
    stats["mirrored_pairs"] = same
    if same >= 3: add("SYMMETRY_STIFF", "limbs", f"{same} of 4 limb pairs mirror each other within 3 deg: a paper doll",
                      "give the arms different jobs and the legs different loads", "WARN")
    # GESTURE_STRAIGHT: crown-neck-chest-pelvis-standing ankle hug their chord
    stand = feet[0] if feet else "n"
    chain = np.asarray([J["crown"], J["neck"], ((np.asarray(J["neck"]) + np.asarray(J["waist"])) / 2).tolist(), J["pelvis"], J[f"an_{stand}"]], float)
    a, b = chain[0], chain[-1]; d = b - a; Ld = np.hypot(*d) or 1
    dev = max(abs((p - a)[0] * d[1] - (p - a)[1] * d[0]) / Ld for p in chain) / hu
    stats["gesture_dev_hu"] = round(float(dev), 3)
    vertical = abs(_ang(d) - 90) < 3
    spine = np.asarray([J["crown"], J["neck"], J["waist"], J["pelvis"]], float); sa, sb = spine[0], spine[-1]; sd = sb - sa
    sdev = max(abs((q - sa)[0] * sd[1] - (q - sa)[1] * sd[0]) / (np.hypot(*sd) or 1) for q in spine) / hu
    spine_upright = sdev < 0.1 and abs(abs(_ang(sd)) - 90) < 4
    stats["spine_dev_hu"] = round(float(sdev), 3)
    if dev < 0.15 or (vertical and abs(ts) < 1) or spine_upright:
        add("GESTURE_STRAIGHT", "spine", f"the line of action deviates only {dev:.2f} hu from straight: stiff",
            "give the pose a C or S line of action (figure gesture pts) and bend the spine to it", "WARN")
    # PROPORTION: bone pairs equal, landmarks vs style table
    st = STYLES.get(meta.get("style", "hero"))
    for a, b, c in (("sh_n", "el_n", "upper arm near"), ("sh_f", "el_f", "upper arm far")):
        L = np.hypot(*(np.asarray(J[b]) - np.asarray(J[a]))) / hu / meta.get("foreshorten", {}).get("upper_arm_" + a[-1], 1.0)
        if abs(L - st["upper_arm"]) > 0.25 * st["upper_arm"]:
            add("PROPORTION", c, f"{c} is {L:.2f} hu (style {meta.get('style')} {st['upper_arm']})", "keep bone lengths from the style table", "WARN")
    return probs, stats


def limb_symmetric(outer, inner, a, b):
    """LIMB_SYMMETRIC: both contours sit at the same distance from the bone all along (a capsule / paper doll)"""
    if len(outer) < 5 or len(inner) < 5: return False
    a = np.asarray(a, float); b = np.asarray(b, float); d = b - a; L = np.hypot(*d) or 1
    def dist(c): c = np.asarray(c, float); return np.abs((c - a)[:, 0] * d[1] - (c - a)[:, 1] * d[0]) / L
    wo, wi = dist(outer), dist(inner)
    return float(np.max(np.abs(wo - wi)) / (np.mean(wo) + 1e-6)) < 0.06


# ================================================================================================= connected anatomy (Phase 7)
# A 3D skeleton with fixed bone lengths drives everything below it: the 2D doll joints every existing op reads, the anatomy
# lofts the surface is built from, the foreshortening, depth order, contacts and joint-limit checks. Absent `rig` key = the
# legacy 2D pose path above, unchanged. Axes (character space): +x = the character's LEFT, +y = up, +z = forward. Yaw + turns
# the front toward image right (same convention as figure.yaw). `n`/`f` labels: n = the nearer side in this view.
RIG_SURFACE = {   # half-widths in hu from TEMPLATES/bodies.md section 2 (book rules + estimated numbers); male shoulder joints here use the measured comics width instead (DATA/comics/SUMMARY.md: shoulder width m 1.55 H n=3, f 1.23 H n=5, read at the joints), muscle/fat 0..1 are estimated
    "heroine_avg":      {"sh_joint": .62, "sh_outer": .80, "rib": .60, "waist": .42, "hip_joint": .34, "hip_outer": .82, "neck": .20, "upper_arm": .15, "thigh": .40, "calf": .25, "foot": .85, "muscle": .3, "fat": .15, "bust": .12, "sex": "f"},
    "heroine_slender":  {"sh_joint": .60, "sh_outer": .76, "rib": .55, "waist": .38, "hip_joint": .32, "hip_outer": .74, "neck": .18, "upper_arm": .13, "thigh": .34, "calf": .21, "foot": .85, "muscle": .2, "fat": .1, "bust": .08, "sex": "f"},
    "heroine_athletic": {"sh_joint": .70, "sh_outer": .90, "rib": .62, "waist": .45, "hip_joint": .34, "hip_outer": .80, "neck": .22, "upper_arm": .17, "thigh": .42, "calf": .27, "foot": .90, "muscle": .7, "fat": .08, "bust": .09, "sex": "f"},
    "hero_slim":        {"sh_joint": .70, "sh_outer": .88, "rib": .68, "waist": .52, "hip_joint": .36, "hip_outer": .66, "neck": .24, "upper_arm": .17, "thigh": .40, "calf": .26, "foot": 1.0, "muscle": .3, "fat": .05, "bust": 0., "sex": "m"},
    "hero_avg":         {"sh_joint": .78, "sh_outer": .98, "rib": .75, "waist": .58, "hip_joint": .38, "hip_outer": .70, "neck": .28, "upper_arm": .20, "thigh": .44, "calf": .29, "foot": 1.0, "muscle": .55, "fat": .08, "bust": 0., "sex": "m"},
    "hero_brawny":      {"sh_joint": .92, "sh_outer": 1.18, "rib": .86, "waist": .66, "hip_joint": .40, "hip_outer": .76, "neck": .36, "upper_arm": .30, "thigh": .52, "calf": .40, "foot": 1.05, "muscle": 1.0, "fat": .08, "bust": 0., "sex": "m"},
    "child":            {"sh_joint": .50, "sh_outer": .62, "rib": .55, "waist": .50, "hip_joint": .30, "hip_outer": .55, "neck": .18, "upper_arm": .14, "thigh": .32, "calf": .22, "foot": .65, "muscle": .1, "fat": .35, "bust": 0., "sex": "n", "joint_slim": False},   # bodies.md: a child's joints are not slimmed ([A] p112)
    "elder_f":          {"sh_joint": .62, "sh_outer": .78, "rib": .66, "waist": .62, "hip_joint": .36, "hip_outer": .80, "neck": .22, "upper_arm": .16, "thigh": .42, "calf": .24, "foot": .85, "muscle": .15, "fat": .45, "bust": .10, "sex": "f"},
    "elder_m":          {"sh_joint": .82, "sh_outer": .98, "rib": .78, "waist": .70, "hip_joint": .38, "hip_outer": .72, "neck": .28, "upper_arm": .17, "thigh": .38, "calf": .24, "foot": 1.0, "muscle": .15, "fat": .5, "bust": 0., "sex": "m"},
    "heavy_m":          {"sh_joint": .84, "sh_outer": 1.08, "rib": .92, "waist": .96, "hip_joint": .40, "hip_outer": .86, "neck": .34, "upper_arm": .26, "thigh": .50, "calf": .32, "foot": 1.0, "muscle": .25, "fat": 1.0, "bust": .06, "sex": "m"},   # estimated from comics/anatomy.json fat_and_body_types (men carry belly high, p67)
    "heavy_f":          {"sh_joint": .68, "sh_outer": .92, "rib": .72, "waist": .78, "hip_joint": .38, "hip_outer": 1.04, "neck": .26, "upper_arm": .24, "thigh": .56, "calf": .32, "foot": .9, "muscle": .15, "fat": 1.0, "bust": .16, "sex": "f"},   # estimated: comics p67-68, women gain at hips, buttocks, then bust
}
for _n, _s in RIG_SURFACE.items():   # legacy-shaped entries so the existing figure, torso and limb ops accept these builds (additive)
    BUILDS.setdefault(_n, {"shoulder": _s["sh_joint"], "rib": _s["rib"], "waist": _s["waist"], "hip": _s["hip_outer"], "hip_joint": _s["hip_joint"], "neck": _s["neck"], "bust": _s["bust"], "limb": _s["upper_arm"] / .20})
# proportion tables for ages (bodies.md section 1 landmark table: child 5 heads, elder 7 heads; bone lengths are the row differences, thigh from hip joint at crotch - 0.3, tag book+estimated)
STYLES.setdefault("child", {"heads": 5.0, "neck": .15, "chest": .85, "abdomen": .70, "thigh": 1.35, "shin": .80, "upper_arm": .75, "forearm": .65, "hand": .50, "foot": .75})
STYLES.setdefault("elder", {"heads": 7.0, "neck": .25, "chest": 1.40, "abdomen": .50, "thigh": 2.10, "shin": 1.55, "upper_arm": 1.25, "forearm": .80, "hand": .70, "foot": .95})

# Joint limits in degrees: (hard_min, soft_min, soft_max, hard_max). Estimated clinical ranges (no book states them); the book rule that limits can be broken for
# style if the logic holds (comics/anatomy.json limits_of_motion p70) is the `exceptions` key. Calibrated in tests/test_anatomy.py against the measured poses.
RIG_LIMITS = {
    "elbow": (-8, 0, 145, 165), "knee": (-5, 0, 150, 170), "shoulder_flex": (-65, -50, 175, 185), "shoulder_abduct": (-15, -5, 175, 185), "shoulder_rotate": (-100, -80, 80, 100),
    "hip_flex": (-35, -25, 125, 150), "hip_abduct": (-30, -20, 60, 75), "hip_rotate": (-55, -40, 40, 55), "neck_turn": (-85, -70, 70, 85), "neck_bend": (-55, -45, 55, 70),
    "spine_twist": (-60, -45, 45, 60), "spine_bend": (-40, -30, 75, 100), "spine_side": (-45, -35, 35, 45), "ankle": (-55, -40, 25, 40), "wrist_flex": (-80, -70, 70, 80)}
RIG_LIMIT_SOURCE = "estimated from standard clinical range-of-motion figures; cross-checked against DATA/characters/poses.json and DATA/comics/poses.json in tests/test_anatomy.py"
RIG_MASS = {"head": .081, "trunk_up": .216, "trunk_lo": .281, "upper_arm": .028, "forearm_hand": .022, "thigh": .100, "shank_foot": .061}   # bodies.md section 6 mass model (rounded Dempster, 'general')
MIN_LENS = 2.5        # estimated: nearer than this the perspective divide runs away


def _Rx(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)
def _Ry(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)
def _Rz(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)
def _norm(v):
    v = np.asarray(v, float); n = float(np.linalg.norm(v)); return v / n if n > 1e-9 else v * 0.0
def _rig_angle(a, b):
    """signed angle (deg) from unit a to b around the axis a x b"""
    return math.degrees(math.atan2(float(np.linalg.norm(np.cross(a, b))), float(np.dot(a, b))))


def rig_surface(spec):
    """the surface table for this figure: the build, then `surface` overrides. Only widths: changing them never moves a bone."""
    name = spec.get("build", "hero_avg"); rig = spec.get("rig") or {}
    if name in RIG_SURFACE: S = dict(RIG_SURFACE[name])
    elif name in BUILDS:
        b = BUILDS[name]; limb = b.get("limb", 1.0)
        S = {"sh_joint": b["shoulder"], "sh_outer": b["shoulder"] + .2, "rib": b["rib"], "waist": b["waist"], "hip_joint": b["hip_joint"], "hip_outer": b["hip"], "neck": b["neck"], "upper_arm": .17 * limb * b.get("arm", 1), "thigh": .38 * limb, "calf": .24 * limb, "foot": .95, "muscle": .4, "fat": .1, "bust": b["bust"], "sex": "f" if b["bust"] else "m"}
    else: raise BadOp(f"unknown build {name}", f"one of {', '.join(sorted(set(BUILDS) | set(RIG_SURFACE)))}")
    surf = rig.get("surface") or {}
    vol = float(surf.get("volume", 1.0))
    for k in ("rib", "waist", "hip_outer", "neck", "upper_arm", "thigh", "calf"): S[k] *= vol
    for k, v in surf.items():
        if k in S: S[k] = float(v) * (vol if k in ("rib", "waist", "hip_outer", "neck", "upper_arm", "thigh", "calf") else 1.0)
    S["parts"] = surf.get("parts") or {}; S["volume"] = vol
    return S


def rig_lengths(spec, hu=None):
    st = STYLES.get(spec.get("style", "hero"))
    if st is None: raise BadOp(f"unknown style {spec.get('style')}", f"one of {', '.join(STYLES)}")
    rig = spec.get("rig") or {}; heads = float(spec.get("heads", st["heads"]))
    L = dict(st)
    if spec.get("crotch_frac"):   # same ratio-system rule as figure.pose: legs scale so the crotch sits at this height fraction
        upper = 1 + L["neck"] + L["chest"] + L["abdomen"] + 0.3; legs = upper / float(spec["crotch_frac"]) - (upper - 0.3) - 0.12; k = legs / (L["thigh"] + L["shin"]); L["thigh"] *= k; L["shin"] *= k
    skel = rig.get("skeleton") or {}
    for k, v in (skel.get("scale") or {}).items():
        if k in L: L[k] = L[k] * float(v)
    L["sole"] = float(np.clip(heads - (1 + L["neck"] + L["chest"] + L["abdomen"] + L["thigh"] + L["shin"]), .12, .4))   # ankle above the sole, what is left of the head count (bodies.md ankle row: 0.15-0.25)
    return L


def _stance_fill(rig, L, S):
    """stance presets compile to ordinary rig values before posing, so a stance is only a starting point: explicit keys win (explicit rig keys are merged on top)"""
    st = rig.get("stance")
    if not st: return rig
    if isinstance(st, str): st = {"type": st}
    kind = st["type"]; amt = float(st.get("amount", 1.0)); w = st.get("weight", "l"); wsgn = 1 if w == "l" else -1; free = "r" if w == "l" else "l"
    base = {}; leg_len = L["thigh"] + L["shin"]
    if kind == "contrapposto":
        # hip and shoulder tilts from the p21 demonstration in comics/motion_and_rendering.json (hip 6.2, shoulder -4.2 measured, n=1); line of action = the weight-side crunch (p22)
        h = 6.2 * amt * wsgn; sh = (4.2 * amt * wsgn + h)   # spine side-bend that leaves the shoulder line counter-tilted against the pelvis
        base = {"pelvis": {"hike": h}, "spine": {"side": sh, "bend": 2}, "neck": {"side": -sh * .55},
                f"leg_{w}": {"abduct": -4.0, "flex": 2, "knee": 3},
                f"leg_{free}": {"flex": 14 * amt, "knee": 24 * amt, "abduct": 13, "rotate": 12},
                f"foot_{free}": {"out": 14}, f"foot_{w}": {"out": 8},
                f"arm_{w}": {"abduct": 8, "flex": 4, "elbow": 12}, f"arm_{free}": {"abduct": 12, "flex": -6, "elbow": 22},
                "plumb_weight": w}
    elif kind == "walk":
        d = 1 if st.get("lead", "r") == "r" else -1; lead, trail = ("r", "l") if d > 0 else ("l", "r")
        base = {"spine": {"bend": 3, "twist": 7 * d}, "pelvis": {"twist": -6 * d, "hike": 2 * d},
                f"leg_{lead}": {"flex": 24, "knee": 8}, f"foot_{lead}": {"flex": 10}, f"leg_{trail}": {"flex": -16, "knee": 18}, f"foot_{trail}": {"flex": -22},
                f"arm_{lead}": {"flex": -22, "elbow": 18, "abduct": 6}, f"arm_{trail}": {"flex": 28, "elbow": 34, "abduct": 6}}
    elif kind == "run":   # run_drive, TEMPLATES/bodies.md 10.2: torso leans forward 20, free knee high, arms opposite bent 90-110 (numbers estimated there)
        d = 1 if st.get("lead", "r") == "r" else -1; lead, trail = ("r", "l") if d > 0 else ("l", "r")
        base = {"pelvis": {"bend": 8, "twist": -10 * d}, "spine": {"bend": 12, "twist": 14 * d}, "head": {"bend": -8},
                f"leg_{lead}": {"flex": 72 * amt, "knee": 95, "abduct": 2}, f"foot_{lead}": {"flex": 6}, f"leg_{trail}": {"flex": -22 * amt, "knee": 28}, f"foot_{trail}": {"flex": -35},
                f"arm_{lead}": {"flex": -35, "elbow": 100, "abduct": 8}, f"arm_{trail}": {"flex": 55, "elbow": 105, "abduct": 8}, "airborne": True}
    elif kind == "crouch":  # crouch_low, bodies.md 10.2: pelvis 1.5 hu above the ankles, torso leans 30 (estimated)
        base = {"pelvis": {"bend": 25}, "spine": {"bend": 32, "side": 4 * wsgn}, "neck": {"bend": -28}, "compress": .35,
                "leg_l": {"flex": 118, "knee": 128, "abduct": 22, "rotate": 10}, "leg_r": {"flex": 118, "knee": 128, "abduct": 14, "rotate": 4},
                "foot_l": {"out": 16, "flex": 12}, "foot_r": {"out": 16, "flex": 12},
                "arm_l": {"flex": 40, "elbow": 70, "abduct": 12}, "arm_r": {"flex": 62, "elbow": 54, "abduct": 8}}
    elif kind == "leap":   # jump stretch: arched, arms up; 'draw this pose bolder' [A] p144-145 in bodies.md section 6
        base = {"pelvis": {"bend": -6}, "spine": {"bend": -14, "side": 6 * wsgn}, "neck": {"bend": -12}, "stretch": .25, "airborne": True,
                f"arm_{w}": {"flex": 165, "abduct": 6, "elbow": 8}, f"arm_{free}": {"flex": 150, "abduct": 18, "elbow": 22},
                f"leg_{w}": {"flex": -8, "knee": 14}, f"leg_{free}": {"flex": 34, "knee": 62, "abduct": 6}, f"foot_{w}": {"flex": -32}, f"foot_{free}": {"flex": -28}}
    elif kind == "lunge":  # active: rear leg long, front knee over ankle, torso driving forward. The rear foot is IK'd to the lead foot's ground line so both soles land
        d = 1 if st.get("lead", "r") == "r" else -1; lead, trail = ("r", "l") if d > 0 else ("l", "r")
        pb_, lf_, lk_ = 14.0, 78.0, 82.0; fwd = math.radians(lf_ - pb_); y0 = -(L["thigh"] * math.cos(fwd) + L["shin"] * math.cos(math.radians(lf_ - pb_ - lk_)))
        lng = (L["thigh"] + L["shin"]) * .95; x_ = .4 * d; z_ = -math.sqrt(max(0.05, lng * lng - y0 * y0 - x_ * x_))
        base = {"pelvis": {"bend": pb_, "twist": -8 * d}, "spine": {"bend": 12, "twist": 12 * d}, "neck": {"bend": -14},
                f"leg_{lead}": {"flex": lf_, "knee": lk_, "abduct": 6}, f"foot_{trail}": {"out": 12}, f"foot_{lead}": {"out": 8},
                f"arm_{lead}": {"flex": 92, "abduct": 6, "elbow": 6}, f"arm_{trail}": {"flex": -34, "elbow": 58, "abduct": 14},
                "reach": {f"foot_{trail}": {"to": [x_, y0, z_], "hint": [x_, 0.0, z_ * .3 + 1.0]}}}
    elif kind == "seated":   # thigh level, knee over ankle by default; comics/poses.json seated group has thighs near level (leg_near_upper mean 107.8 world, wide sd)
        hk = float(st.get("knee", 90)); ht = float(st.get("thigh", 88))
        base = {"pelvis": {"bend": 4}, "spine": {"bend": 8, "side": 3 * wsgn}, "neck": {"bend": -6},
                "leg_l": {"flex": ht, "knee": hk, "abduct": 7, "rotate": 3}, "leg_r": {"flex": ht, "knee": hk, "abduct": 7, "rotate": 3},
                "foot_l": {"out": 9}, "foot_r": {"out": 9},
                "arm_l": {"flex": 16, "abduct": 8, "elbow": 58}, "arm_r": {"flex": 8, "abduct": 8, "elbow": 66}}
    elif kind == "recline":   # propped back on the elbows, forearms on the floor, one knee up. Comics viewed these panels but marked none (SUMMARY.md, p89/p91/p97), so numbers are estimated; feet and hands come from IK to the floor
        lean = float(st.get("lean", 50)); hipY = -.49; lng = L["thigh"] + L["shin"]; UA, FA = L["upper_arm"], L["forearm"]; trunk = L["abdomen"] + L["chest"]; ye = hipY + .12
        while trunk * math.cos(math.radians(lean)) - .18 - ye > UA * .78 and lean < 80: lean += 2     # lean until the elbows can reach the floor (the arm's length sets how far back the chest can go; long-limbed styles lean less)
        pl = lean * .72; yb = trunk * math.cos(math.radians(lean)) - .18; zs = -trunk * math.sin(math.radians(lean)); dy = yb - ye; dz = math.sqrt(max(0.0, UA * UA - dy * dy))
        base = {"pelvis": {"bend": -pl}, "spine": {"bend": -(lean - pl) + 6}, "neck": {"bend": lean * .8},
                "foot_l": {"out": 8}, "foot_r": {"out": 14},
                "reach": {"foot_l": {"to": [.55, hipY + L["sole"], lng * .58], "hint": [.8, 2.0, lng * .35]}, "foot_r": {"to": [-.5, hipY + L["sole"], lng * .97], "hint": [-.5, 2.0, lng * .5]},
                          "hand_l": {"elbow_y": ye}, "hand_r": {"elbow_y": ye}}}
    elif kind == "kneel":
        base = {"pelvis": {"bend": 6}, "spine": {"bend": 6},
                "leg_l": {"flex": 0, "knee": 92}, "leg_r": {"flex": 80, "knee": 86, "abduct": 8},
                "foot_l": {"flex": -35}, "arm_l": {"abduct": 10, "elbow": 20}, "arm_r": {"flex": 12, "elbow": 74}}
    else: raise BadOp(f"unknown stance '{kind}'", "contrapposto | walk | run | crouch | leap | lunge | seated | recline | kneel")
    return _merge_rig(base, {k: v for k, v in rig.items() if k != "stance"}, stance=kind, stance_spec=st)


def _merge_rig(base, over, **extra):
    out = {}
    for k, v in base.items(): out[k] = dict(v) if isinstance(v, dict) else v
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict): out[k] = dict(out[k], **v)
        else: out[k] = v
    out.update(extra)
    return out


def _ik3(a, target, l1, l2, pole, knee):
    """two-bone IK in 3D -> (mid joint, end, stretch shortfall). `pole`: a point the mid joint is pushed toward. knee=True bends the other way (the shin folds back)."""
    a = np.asarray(a, float); t = np.asarray(target, float); d = t - a; D = float(np.linalg.norm(d))
    out = max(0.0, D - (l1 + l2)); D = min(max(D, abs(l1 - l2) + 1e-4), l1 + l2 - 1e-4)
    u = _norm(d); cosA = (l1 * l1 + D * D - l2 * l2) / (2 * l1 * D); cosA = max(-1, min(1, cosA))
    perp = np.asarray(pole, float) - a; perp = _norm(perp - u * (perp @ u))
    if np.linalg.norm(perp) < 1e-6: perp = _norm(np.cross(u, [0.0, 0.0, 1.0]))
    mid = a + u * l1 * cosA + perp * l1 * math.sqrt(max(0, 1 - cosA * cosA))
    end = a + u * D
    return mid, end, out


def _limb_angles(rel, s, bend):
    """(flex, abduct, rotate) of a limb frame in its parent's frame, using the same decomposition the rig composes it with: Rz(s*abduct) Rx(-flex) Ry(s*rotate). flex and abduct stay stable at 90 (flex in the sagittal plane, abduct out of it). A nearly straight limb has no defined axial rotation: 0."""
    dl = _norm(rel @ np.array([0, -1.0, 0])); fl = math.degrees(math.atan2(dl[2], -dl[1])); ab = s * math.degrees(math.asin(float(np.clip(dl[0], -1, 1))))
    zv = rel @ np.array([0, 0, 1.0]); ax = np.cross([0, -1.0, 0], dl); sn = float(np.linalg.norm(ax)); ro = 0.0
    if bend >= 35 and dl[1] < .98:   # swing-twist: the anterior carried along the shortest swing, compared with the frame's real anterior around the bone
        cs = float(-dl[1]); ax = ax / max(sn, 1e-9); z0 = np.array([0, 0, 1.0]); swung = z0 * cs + np.cross(ax, z0) * sn + ax * (ax @ z0) * (1 - cs)
        ro = s * math.degrees(math.atan2(float(np.cross(swung, zv) @ dl), float(swung @ zv)))
    return fl, ab, ro


def _frame_from_dirs(d, bend_dir, knee):
    """a bone frame: R @ (0,-1,0) = d; the elbow (or knee) bends toward +z (or -z) in the frame, so local z points where bend_dir says"""
    d = _norm(d); z = np.asarray(bend_dir, float); z = z - d * (z @ d); nz = np.linalg.norm(z)
    z = z / nz if nz > 1e-6 else _norm(np.cross(d, [1.0, 0.0, 0.0]))
    if knee: z = -z
    y = -d; x = np.cross(y, z)
    return np.c_[x, y, z]


def pose_rig(spec):
    """the 3D rig: see the `rig` keys in RIG_DOC. Returns the same shape as pose(): joints (2D doll) + meta, with meta['rig'] holding the 3D solve."""
    L0 = dict(rig_lengths(spec)); S = rig_surface(spec)
    heads = float(spec.get("heads", STYLES[spec.get("style", "hero")]["heads"]))
    hu = float(spec["hu"]) if spec.get("hu") else float(spec["height"]) / heads
    rig = _stance_fill(dict(spec.get("rig") or {}), L0, S)
    g = lambda k: rig.get(k) or {}
    yaw = float(spec.get("body_yaw", rig.get("yaw", 0.0))); pitch = float(rig.get("pitch", 0.0)); roll = float(rig.get("roll", 0.0))
    comp = float(rig.get("compress", 0.0)); stre = float(rig.get("stretch", 0.0)); L = dict(L0)
    # compression and stretch are length-keeping visual controls on the trunk only (animation/principles.json squash_stretch_volume: volume kept; widths respond in the loft).
    # The trunk shortens or lengthens by this share; arm and leg bones never change (pose-change proportion rule, comics construction: bones are fixed).
    L["abdomen"] = L0["abdomen"] * (1 - comp + stre)
    line = spec.get("gesture") or rig.get("line")   # primary line of action (image points head->mid->foot) tips the spine; sign and split by view: a front view reads it as side-bend, a profile as forward bend
    if line:
        curve = fit_gesture(line["pts"]); root_ = np.asarray(spec["root"], float); i0 = int(np.argmin(np.hypot(*(curve - root_).T)))
        trunk_px = (L["abdomen"] + L["chest"]) * hu; i1 = int(np.argmin(np.abs(curve[:, 1] - (curve[i0][1] - trunk_px)))) if abs(curve[0, 1] - curve[-1, 1]) > 1e-6 else max(0, i0 - 20)
        def tilt(u_):                     # image angle from vertical of a vector, + toward image right, whichever way the vector points along the curve
            if u_[1] > 0: u_ = -u_
            return math.degrees(math.atan2(u_[0], -u_[1]))
        lean = tilt(curve[i1] - root_) if np.hypot(*(curve[i1] - root_)) > 1e-6 else 0.0     # the spine's overall tilt: from the pelvis up to where the line sits at neck height
        tan0 = curve[min(len(curve) - 1, i0 + 2)] - curve[max(0, i0 - 2)]
        cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        sp = dict(g("spine")); sp["side"] = float(sp.get("side", 0.0)) + lean * cy; sp["bend"] = float(sp.get("bend", 0.0)) + lean * sy
        pv = dict(g("pelvis")); pv["hike"] = float(pv.get("hike", 0.0)) - .35 * (tilt(tan0) - lean) * cy; rig = dict(rig, spine=sp, pelvis=pv)
    R0 = _Rz(roll) @ _Ry(yaw)
    P = np.zeros(3)
    tilt_rest = {"f": 12.0, "m": 6.0}.get(S["sex"], 6.0) * float(rig.get("pelvic_tilt", 0.0))   # bodies.md torso: forward_tilt_deg f 12 m 6 (optional, default off)
    pb, ps, pt = g("pelvis").get("bend", 0.0) + tilt_rest, g("pelvis").get("hike", 0.0), g("pelvis").get("twist", 0.0)
    Rp = R0 @ _Ry(pt) @ _Rz(ps) @ _Rx(pb)
    sb, ss, st_ = g("spine").get("bend", 0.0) - tilt_rest * .7, g("spine").get("side", 0.0), g("spine").get("twist", 0.0)
    Rw = Rp @ _Rx(sb * .6) @ _Rz(-ss * .6) @ _Ry(st_ * .5)   # bend shared 60 abdomen / 40 chest-neck (bodies.md section 4, general)
    Rc = Rw @ _Rx(sb * .4) @ _Rz(-ss * .4) @ _Ry(st_ * .5)
    waist = P + Rw @ np.array([0, L["abdomen"], 0.0]); neck = waist + Rc @ np.array([0, L["chest"], 0.0])
    nb, ns, nt = g("neck").get("bend", 0.0), g("neck").get("side", 0.0), g("neck").get("turn", 0.0)
    Rn = Rc @ _Rx(nb * .5) @ _Rz(-ns * .5) @ _Ry(nt * .5)
    hb, hs, ht = g("head").get("bend", 0.0), g("head").get("side", 0.0), g("head").get("turn", 0.0)
    Rh = Rn @ _Rx(nb * .5 + hb) @ _Rz(-ns * .5 - hs) @ _Ry(nt * .5 + ht)
    chin = neck + Rn @ np.array([0, L["neck"], 0.0]); crown = chin + Rh @ np.array([0, 1.0, 0.0])
    # ------ pelvis width joints and the shoulder girdle
    j3 = {"pelvis": P, "waist": waist, "neck": neck, "chin": chin, "crown": crown, "head_c": (chin + crown) / 2}
    drop = STYLES[spec.get("style", "hero")].get("sh_drop", .18)
    frames = {"pelvis": Rp, "waist": Rw, "chest": Rc, "neck": Rn, "head": Rh}
    arms = {}; legs = {}
    for side, s in (("l", 1.0), ("r", -1.0)):
        ag = g(f"arm_{side}"); fl = float(ag.get("flex", 0.0)); ab = float(ag.get("abduct", 6.0)); ro = float(ag.get("rotate", 0.0)); el_ = float(ag.get("elbow", 0.0))
        # shoulder girdle: bodies.md section 4 'shoulder_raise' dy = -0.25 hu * max(0, sin(elev - 90)); clavicle elevates with the arm (comics p70, breast rises with the raised arm because pec attaches to humerus)
        Ra_rest = _Rz(s * ab) @ _Rx(-fl) @ _Ry(s * ro)
        elev = _rig_angle(np.array([0, -1.0, 0]), Ra_rest @ np.array([0, -1.0, 0]))
        gird = g(f"girdle_{side}"); raise_ = float(gird.get("elevate", .25 * max(0.0, math.sin(math.radians(elev - 90)))))   # estimated numbers, book rule
        protr = float(gird.get("protract", .12 * max(0.0, math.sin(math.radians(min(elev, 110) * (1 if fl > 0 else 0))))))
        sh = neck + Rc @ np.array([s * S["sh_joint"] * float(spec.get("shoulder_scale", 1.0)), -drop + raise_, protr])
        Ru = Rc @ Ra_rest
        el = sh + Ru @ np.array([0, -L["upper_arm"], 0.0])
        Rf = Ru @ _Rx(-el_) @ _Ry(s * float(ag.get("pronate", 0.0)))
        wr = el + Rf @ np.array([0, -L["forearm"], 0.0])
        Rh_ = Rf @ _Rx(-float(ag.get("wrist_flex", 0.0))) @ _Rz(s * float(ag.get("wrist_dev", 0.0)))
        arms[side] = dict(sh=sh, el=el, wr=wr, Ru=Ru, Rf=Rf, Rh=Rh_, elbow=el_, flex=fl, abduct=ab, rotate=ro, elev=elev, raise_=raise_)
        lg = g(f"leg_{side}"); lf = float(lg.get("flex", 0.0)); la = float(lg.get("abduct", 2.0)); lr = float(lg.get("rotate", 0.0)); kn_ = float(lg.get("knee", 0.0))
        hip = Rp @ np.array([s * S["hip_joint"], 0.0, 0.0])
        Rt = Rp @ _Rz(s * la) @ _Rx(-lf) @ _Ry(s * lr)
        kn = hip + Rt @ np.array([0, -L["thigh"], 0.0])
        Rs = Rt @ _Rx(kn_)
        an = kn + Rs @ np.array([0, -L["shin"], 0.0])
        fg = g(f"foot_{side}"); fo = float(fg.get("out", 8.0)); ff = float(fg.get("flex", 0.0))
        legs[side] = dict(hip=hip, kn=kn, an=an, Rt=Rt, Rs=Rs, knee=kn_, flex=lf, abduct=la, rotate=lr, out=fo, foot_flex=ff, flat=fg.get("flat"))
    # the weight ankle comes under the neck pit in contrapposto (bodies.md section 6: 'neck pit roughly above the ankle of the standing leg', tol 0.3 hu)
    if rig.get("plumb_weight"):   # expressed in the figure's own frame so the pose reads the same from any view
        w = rig["plumb_weight"]; hip_ = R0.T @ legs[w]["hip"]; neck_ = R0.T @ neck; full = (L["thigh"] + L["shin"]) * .992
        dxz = math.hypot(neck_[0] - hip_[0], neck_[2] - hip_[2]); y_ = hip_[1] - math.sqrt(max(.01, full * full - dxz * dxz))
        rig_reach = dict(g("reach")); rig_reach.setdefault(f"foot_{w}", {"to": [float(neck_[0]), float(y_), float(neck_[2])], "hint": [float(hip_[0]), 0.0, float(hip_[2] + 1.0)]}); rig = dict(rig, reach=rig_reach)
    # ------ reach (3D IK) overrides FK for named limbs; a secondary line of action is an image-plane reach
    Rcam = _Rx(pitch)
    root = [float(spec["root"][0]), float(spec["root"][1])]; lens = rig.get("lens")
    lens = max(MIN_LENS, float(lens)) if lens else None
    reach_map = dict(rig.get("reach") or {})
    for sec in rig.get("secondary", []) or []:   # image-plane line of action for a limb: [shoulder/hip side point(ignored), mid, end] drives the elbow/knee and wrist/ankle
        chain = sec["chain"]; pts = sec["pts"]
        kind, side_ = chain.split("_"); base = arms[side_]["sh"] if kind == "arm" else legs[side_]["hip"]
        mid2, end2 = np.asarray(pts[-2], float), np.asarray(pts[-1], float)
        def to3(p2, ref):  # back-project at the reference depth (orthographic; a perspective lens is applied to the projected drawing only)
            cam = Rcam @ ref; return Rcam.T @ np.array([(p2[0] - root[0]) / hu, -(p2[1] - root[1]) / hu, cam[2]])
        endp = arms[side_]["wr"] if kind == "arm" else legs[side_]["an"]; midp = arms[side_]["el"] if kind == "arm" else legs[side_]["kn"]
        key = ("hand_" if kind == "arm" else "foot_") + side_
        if key not in reach_map: reach_map[key] = {"to": [float(v) for v in to3(end2, endp)], "hint": [float(v) for v in to3(mid2, midp)], "world": True}
    for key, r in reach_map.items():
        part, side_ = key.split("_"); s_ = 1.0 if side_ == "l" else -1.0
        if r.get("elbow_y") is not None:   # forearm-on-the-floor: the elbow lands at world height y just outside the shoulder, the forearm lies forward along the body heading
            sh = arms[side_]["sh"]; yE = float(r["elbow_y"]); dy = sh[1] - yE; UA = L["upper_arm"]; dxz = math.sqrt(max(1e-4, UA * UA * .97 - dy * dy)); hdg = R0 @ np.array([0, 0, 1.0]); out_ = R0 @ np.array([s_, 0, 0.0])
            elb = np.array([sh[0], yE, sh[2]]) + _norm(out_ * .6 + hdg * .35) * dxz
            wr_t = elb + _norm(hdg * .96 + out_ * .14) * L["forearm"] * .985
            r = {"to": [float(v) for v in wr_t], "hint": [float(v) for v in elb], "world": True}
        if not r.get("world"):   # reach targets are given in the figure's own frame (+z = where the body faces before yaw), so a pose survives a change of view
            r = dict(r, to=[float(v) for v in R0 @ np.asarray(r["to"], float)], hint=None if r.get("hint") is None else [float(v) for v in R0 @ np.asarray(r["hint"], float)])
        if part == "hand":
            A = arms[side_]; pole = np.asarray(r["hint"] if r.get("hint") is not None else A["el"], float); l1, l2 = L["upper_arm"], L["forearm"]
            el, wr, out = _ik3(A["sh"], r["to"], l1, l2, pole, False)
            d1 = _norm(el - A["sh"]); d2 = _norm(wr - el); perp = np.asarray(pole, float) - el
            bend_dir = np.cross(np.cross(d1, d2), d1)
            if np.linalg.norm(bend_dir) < 1e-5: bend_dir = perp
            Ru = _frame_from_dirs(d1, bend_dir, False); Rf = _frame_from_dirs(d2, -d1, False)
            fl, ab, ro = _limb_angles(Rc.T @ Ru, s_, 180 - _rig_angle(-d1, d2))
            A.update(el=el, wr=wr, Ru=Ru, Rf=Rf, Rh=Rf, elbow=180 - _rig_angle(-d1, d2), flex=fl, abduct=ab, rotate=ro, elev=_rig_angle(np.array([0, -1.0, 0]), Rc.T @ d1), reach_gap=out)
        else:
            A = legs[side_]; pole = np.asarray(r["hint"] if r.get("hint") is not None else A["kn"] + A["Rt"] @ np.array([0, 0, 0.5]), float); l1, l2 = L["thigh"], L["shin"]
            kn, an, out = _ik3(A["hip"], r["to"], l1, l2, pole, True)
            d1 = _norm(kn - A["hip"]); d2 = _norm(an - kn); bend_dir = np.cross(np.cross(d1, d2), d1)
            if np.linalg.norm(bend_dir) < 1e-5: bend_dir = -(np.asarray(pole, float) - kn)
            Rt = _frame_from_dirs(d1, bend_dir, True); Rs = Rt @ _Rx(180 - _rig_angle(-d1, d2)) if False else _frame_from_dirs(d2, -d1, True)
            fl, ab, ro = _limb_angles(Rp.T @ Rt, s_, 180 - _rig_angle(-d1, d2))
            A.update(kn=kn, an=an, Rt=Rt, Rs=Rs, knee=180 - _rig_angle(-d1, d2), flex=fl, abduct=ab, rotate=ro, reach_gap=out)
    # hands and feet: orientation, end points
    for side, s in (("l", 1.0), ("r", -1.0)):
        A = arms[side]; h = A["Rh"]; hand_L = L["hand"]
        j3[f"sh_{side}"] = A["sh"]; j3[f"el_{side}"] = A["el"]; j3[f"wr_{side}"] = A["wr"]; j3[f"hd_{side}"] = A["wr"] + h @ np.array([0, -hand_L * .55, 0.0]); j3[f"ft_{side}"] = A["wr"] + h @ np.array([0, -hand_L, 0.0])
        frames[f"upper_arm_{side}"] = A["Ru"]; frames[f"forearm_{side}"] = A["Rf"]; frames[f"hand_{side}"] = h
        G = legs[side]; Rs = G["Rs"]
        if G.get("flat", True) is not False and rig.get("plant_feet", True):   # a planted foot stays flat on the ground: foot pointing along the leg's horizontal heading (no dorsiflexion unless asked)
            hd_f = Rp @ _Ry(s * float(np.clip(G["rotate"], -35, 35))) @ np.array([0, 0, 1.0]); hd_f[1] = 0.0   # toes follow the pelvis heading and the leg's axial rotation (a bare IK frame is arbitrary when the leg is nearly straight)
            hd_f = _norm(hd_f); y = np.array([0, 1.0, 0]); x = np.cross(y, hd_f); Rf_ = np.c_[x, y, hd_f]
            Rf_ = Rf_ @ _Ry(s * G["out"] + (0.0 if abs(G["foot_flex"]) < 1e-6 else 0.0)) @ _Rx(-G["foot_flex"])
        else:
            Rf_ = Rs @ _Ry(s * G["out"]) @ _Rx(-G["foot_flex"])
        frames[f"thigh_{side}"] = G["Rt"]; frames[f"shin_{side}"] = G["Rs"]; frames[f"foot_{side}"] = Rf_
        an = G["an"]; j3[f"hip_{side}"] = G["hip"]; j3[f"kn_{side}"] = G["kn"]; j3[f"an_{side}"] = an
        j3[f"toe_{side}"] = an + Rf_ @ np.array([0, 0, L["foot"] * .85]); j3[f"heel_{side}"] = an + Rf_ @ np.array([0, -L["sole"], -.24 * L["foot"]]); j3[f"ball_{side}"] = an + Rf_ @ np.array([0, -L["sole"], .62 * L["foot"]])
    # ------ projection (camera pitch on the world, then orthographic or a lens: bodies.md section 7, k = f / (f - z), 12 normal, 6 dramatic)
    def proj_z(p):
        q = Rcam @ np.asarray(p, float); z = float(q[2]); k = (lens / max(lens - z, .2)) if lens else 1.0
        return (root[0] + q[0] * hu * k, root[1] - q[1] * hu * k), z, k
    # solve the root so a planted figure's feet stand on ground_y (the root's y is then decided by the rig, its x is still the given x)
    ground_y = spec.get("ground_y")
    if ground_y is not None and rig.get("plant", False):
        lows = []
        for side in ("l", "r"):
            fg = j3[f"heel_{side}"]; (_, ky), _, _ = proj_z(fg); lows.append(ky)
            fg = j3[f"ball_{side}"]; (_, ky2), _, _ = proj_z(fg); lows.append(ky2)
        for c in rig.get("contacts", []) or []:
            if c.get("on") == "ground":
                n_ = c["part"]
                pt = {"hand": "hd_", "elbow": "el_", "knee": "kn_"}.get(n_.split("_")[0])
                if pt and n_[-1] in "lr": q_ = j3[pt + n_[-1]]
                elif n_ == "pelvis": q_ = j3["pelvis"] + Rp @ np.array([0, -.6, -.18])    # the sit bones (estimated from the pelvis mass and glute depth)
                elif n_ in j3: q_ = j3[n_]
                else: continue
                (_, ky), _, _ = proj_z(q_); lows.append(ky)
        root[1] = root[1] + float(ground_y) - max(lows)
    # near = the nearer hip (ties break toward the character's right on a front or right-turned view, matching figure.py: facing +1)
    z_l = proj_z(j3["hip_l"])[1]; z_r = proj_z(j3["hip_r"])[1]
    near = "r" if z_r > z_l + 1e-6 or (abs(z_r - z_l) <= 1e-6 and norm_yaw(yaw) >= 0) else "l"; far = "l" if near == "r" else "r"
    facing = 1 if near == "r" else -1
    J = {}; depth = {}; scale = {}
    for k, p in j3.items():
        xy, z, kk = proj_z(p); depth[k] = z; scale[k] = kk
        J[k[:-1] + ("n" if k[-1] == near else "f") if k[-2:] in ("_l", "_r") else k] = (float(xy[0]), float(xy[1]))
    for k in list(J):   # J keys: replace ('sh_l' -> 'sh_n' etc.). hd_/ft_/toe_/heel_/ball_ keep the same near/far mapping.
        pass
    # doll angles for ops that read the 2D convention (image world, y down)
    ANG = {}; pj = lambda a, b: _ang(np.asarray(J[b], float) - np.asarray(J[a], float))
    ANG["abdomen"] = pj("pelvis", "waist"); ANG["chest"] = pj("waist", "neck"); ANG["neck"] = pj("neck", "chin"); ANG["head"] = pj("chin", "crown")
    ANG["pelvis_tilt"] = _ang(np.asarray(J["hip_f"], float) - np.asarray(J["hip_n"], float)) * 1.0; ANG["shoulder_tilt"] = 0.0
    if abs(ANG["pelvis_tilt"]) > 90: ANG["pelvis_tilt"] -= math.copysign(180, ANG["pelvis_tilt"])
    for s_, nm in (("n", "near"), ("f", "far")):
        ANG[f"arm_{nm}_upper"] = pj(f"sh_{s_}", f"el_{s_}"); ANG[f"arm_{nm}_lower"] = pj(f"el_{s_}", f"wr_{s_}")
        ANG[f"leg_{nm}_upper"] = pj(f"hip_{s_}", f"kn_{s_}"); ANG[f"leg_{nm}_lower"] = pj(f"kn_{s_}", f"an_{s_}"); ANG[f"foot_{nm}"] = pj(f"an_{s_}", f"toe_{s_}")
    # foreshorten factors: projected / true length of each bone (figure.pose convention: <1 pointing toward or away from the viewer)
    fs = {}
    dist2 = lambda a, b: float(np.hypot(*(np.asarray(J[a], float) - np.asarray(J[b], float))))
    for bn, a, b, ln in (("upper_arm", "sh", "el", "upper_arm"), ("forearm", "el", "wr", "forearm"), ("thigh", "hip", "kn", "thigh"), ("calf", "kn", "an", "shin")):
        for s_ in "nf": fs[f"{bn}_{s_}"] = min(1.0, dist2(f"{a}_{s_}", f"{b}_{s_}") / max(L[ln] * hu, 1e-6))
    # facing (yaw) per segment from the frames
    def frame_yaw(R, pts=None): v = R @ np.array([0, 0, 1.0]); return norm_yaw(math.degrees(math.atan2(v[0], v[2])))
    pelvis_yaw = frame_yaw(Rp)   # a flexed thigh's frame tips over the hip, so limb facing is the pelvis yaw plus the axial rotation of the limb, never the tilted frame
    def limb_yaw(side): return norm_yaw(pelvis_yaw + (1.0 if side == "l" else -1.0) * float(np.clip(legs[side]["rotate"], -90, 90)))
    def foot_yaw(side):
        v = frames[f"foot_{side}"] @ np.array([0, 0, 1.0]); return norm_yaw(math.degrees(math.atan2(v[0], v[2]))) if math.hypot(v[0], v[2]) > .25 else limb_yaw(side)
    YW = {"head": frame_yaw(Rh), "chest": frame_yaw(Rc), "pelvis": pelvis_yaw, "thigh_n": limb_yaw(near), "thigh_f": limb_yaw(far), "shin_n": limb_yaw(near), "shin_f": limb_yaw(far), "foot_n": foot_yaw(near), "foot_f": foot_yaw(far)}
    # 3D checks material: contacts, centre of mass (bodies.md section 6), support polygon, joint limits
    com = {}; total = 0.0
    def addm(name, p, m):
        nonlocal total; com[name] = (np.asarray(p, float), m); total += m
    addm("head", (crown + chin) / 2, RIG_MASS["head"]); addm("trunk_up", (waist + neck) / 2, RIG_MASS["trunk_up"]); addm("trunk_lo", (P + waist) / 2, RIG_MASS["trunk_lo"])
    for side in ("l", "r"):
        A = arms[side]; G = legs[side]
        addm(f"ua_{side}", A["sh"] + (A["el"] - A["sh"]) * .44, RIG_MASS["upper_arm"]); addm(f"fa_{side}", A["el"] + (j3[f"hd_{side}"] - A["el"]) * .5, RIG_MASS["forearm_hand"])
        addm(f"th_{side}", G["hip"] + (G["kn"] - G["hip"]) * .43, RIG_MASS["thigh"]); addm(f"sh_{side}", G["kn"] + (j3[f"toe_{side}"] - G["kn"]) * .45, RIG_MASS["shank_foot"])
    com3 = sum(p * m for p, m in com.values()) / total
    contacts = rig.get("contacts")
    if contacts is None:
        contacts = [] if rig.get("airborne") else [{"part": f"foot_{s}", "on": "ground"} for s in ("l", "r")]
    support = []
    for c in contacts:
        n = c["part"]
        if n.startswith("foot_"):
            for pt_ in ("heel_", "ball_", "toe_"): support.append(j3[pt_ + n[5:]])
        elif n == "seat" or n == "pelvis": support.append(P + Rp @ np.array([0, -.6, -.18]))
        elif n.startswith("elbow_"): support.append(j3[f"el_{n[6:]}"])
        elif n.startswith("hand_"): support.append(j3[f"hd_{n[5:]}"])
        elif n.startswith("knee_"): support.append(j3[f"kn_{n[5:]}"])
        elif n in j3: support.append(j3[n])
    limits = []
    def lim(name, value, key, j):
        lo2, lo1, hi1, hi2 = RIG_LIMITS[key]; limits.append({"joint": name, "kind": key, "value": round(float(value), 1), "soft": [lo1, hi1], "hard": [lo2, hi2], "at": j})
    for side in ("l", "r"):
        A = arms[side]; G = legs[side]; nj = "n" if side == near else "f"
        lim(f"elbow_{side}", A["elbow"], "elbow", f"el_{nj}"); lim(f"shoulder_flex_{side}", A["flex"], "shoulder_flex", f"sh_{nj}"); lim(f"shoulder_abduct_{side}", A["abduct"], "shoulder_abduct", f"sh_{nj}")
        lim(f"shoulder_rotate_{side}", A["rotate"], "shoulder_rotate", f"sh_{nj}")
        lim(f"knee_{side}", G["knee"], "knee", f"kn_{nj}"); lim(f"hip_flex_{side}", G["flex"], "hip_flex", f"hip_{nj}"); lim(f"hip_abduct_{side}", G["abduct"], "hip_abduct", f"hip_{nj}"); lim(f"hip_rotate_{side}", G["rotate"], "hip_rotate", f"hip_{nj}")
        lim(f"ankle_{side}", G["foot_flex"], "ankle", f"an_{nj}")
    lim("spine_twist", st_, "spine_twist", "waist"); lim("spine_bend", sb, "spine_bend", "waist"); lim("spine_side", ss, "spine_side", "waist")
    lim("neck_turn", nt + ht, "neck_turn", "neck"); lim("neck_bend", nb + hb, "neck_bend", "neck")
    meta = {"foreshorten": fs, "hu": hu, "style": spec.get("style", "hero"), "build": spec.get("build", "hero_avg"), "facing": facing, "angles": ANG, "ground_y": ground_y,
            "planted": ["n" if s_[5:] == near else "f" for s_ in [c["part"] for c in contacts] if s_.startswith("foot_")] or (["n", "f"] if not rig.get("airborne") else []), "airborne": bool(rig.get("airborne")),
            "gesture": curve.tolist() if line else None, "bones": [("abdomen", "pelvis", "waist"), ("chest", "waist", "neck"), ("neck", "neck", "chin"), ("head", "chin", "crown"),
             ("upper_arm_n", "sh_n", "el_n"), ("forearm_n", "el_n", "wr_n"), ("upper_arm_f", "sh_f", "el_f"), ("forearm_f", "el_f", "wr_f"),
             ("thigh_n", "hip_n", "kn_n"), ("calf_n", "kn_n", "an_n"), ("thigh_f", "hip_f", "kn_f"), ("calf_f", "kn_f", "an_f")], "heads": heads, "yaw": YW}
    meta["rig"] = {"joints3d": {k: [float(v[0]), float(v[1]), float(v[2])] for k, v in j3.items()}, "frames": {k: v.tolist() for k, v in frames.items()},
                   "depth": depth, "near": near, "far": far, "lengths": L0, "surface": {k: v for k, v in S.items() if k != "parts"}, "parts_override": S["parts"],
                   "camera": {"yaw": yaw, "pitch": pitch, "lens": lens, "root": root}, "limits": limits, "com": [float(v) for v in com3],
                   "support": [[float(p[0]), float(p[1]), float(p[2])] for p in support], "contacts": contacts, "stance": rig.get("stance"), "exceptions": list(rig.get("exceptions") or []), "line": curve.tolist() if line else None,
                   "reach": {k: bool(v) for k, v in (rig.get("reach") or {}).items()}, "reach_gap": {f"{k}_{s}": round(float(d.get("reach_gap", 0.0)), 3) for k, D in (("hand", arms), ("foot", legs)) for s, d in D.items()},
                   "girdle": {s: round(arms[s]["raise_"], 3) for s in ("l", "r")}, "compress": comp, "stretch": stre, "skeleton": rig.get("skeleton") or {}}
    return {"joints": J, "meta": meta}


# ================================================================================================= the surface: anatomy lofts (Phase 7)
# Every form is a stack of 3D cross-section rings around its bone, so foreshortening, overlap and turned forms come from the same numbers as the guide rings.
# Limb profiles: bodies.md section 5 'limb_profiles' (base taper + gaussian bumps; lateral/medial from that table, anterior/posterior estimated from the named muscles).
# The numbers there are half-widths for build.limb==1; here they are normalised so the peak matches the build's measured half-width (upper_arm, thigh, calf).
RIG_PROFILE = {
    "upper_arm": {"lat": (.26, .18, [(.08, .12, .10), (.03, .55, .15)]), "med": (.20, .17, [(.07, .48, .16)]), "ant": (.20, .16, [(.075, .46, .14)]), "post": (.21, .17, [(.065, .38, .17)])},
    "forearm":   {"lat": (.18, .11, [(.09, .22, .12)]), "med": (.17, .11, [(.07, .32, .14)]), "ant": (.16, .10, [(.06, .30, .15)]), "post": (.15, .11, [(.04, .25, .15)])},
    "thigh":     {"lat": (.40, .24, [(.05, .12, .08), (.04, .55, .18)]), "med": (.30, .20, [(.07, .18, .12), (.04, .82, .07)]), "ant": (.36, .25, [(.06, .45, .2)]), "post": (.36, .24, [(.05, .35, .2)])},
    "calf":      {"lat": (.22, .12, [(.08, .25, .12)]), "med": (.21, .13, [(.10, .32, .13), (.02, .85, .05)]), "ant": (.15, .12, []), "post": (.21, .13, [(.12, .30, .13)])},
}
RIG_NORM = {"upper_arm": "upper_arm", "forearm": "upper_arm", "thigh": "thigh", "calf": "calf"}
_BONE_REF_WIDTH = {"upper_arm": .20, "forearm": .20, "thigh": .44, "calf": .29}   # hero_avg table values: the profile peak stands for these (bodies.md section 2), so builds change the scale, not the profile shape


def _bump(t, w0, w1, bumps, gain=1.0):
    t = np.asarray(t, float); v = w0 + (w1 - w0) * t
    for a, mu, sig in bumps: v = v + a * gain * np.exp(-.5 * ((t - mu) / sig) ** 2)
    return v


def limb_profile(kind, t, S, flex=0.0, muscle=None, side_dir="lat"):
    """the half-width in hu at t for one of lat/med/ant/post, after build scale, muscle definition, fat and joint narrowing. Used by the loft and by the width checks."""
    pr = RIG_PROFILE[kind][side_dir]
    t = np.asarray(t, float)
    m = S["muscle"] if muscle is None else muscle; fat = S["fat"]
    gain = (0.55 + 0.9 * m) * (1 - 0.45 * fat)   # muscle sets bumps; fat smooths them (comics/anatomy.json p65: fat softens, muscle still sets the outline)
    v = _bump(t, pr[0], pr[1], pr[2], gain)
    # flex: the contracted side gains on its peak, the opposite side flattens (bodies.md section 5: +0.15 sin(theta), -0.08 sin(theta), estimated gains)
    if side_dir == ("ant" if kind in ("upper_arm",) else "post" if kind in ("calf",) else "med") and flex: v = v + .15 * flex * np.sin(np.pi * np.clip(t * 1.3 - .1, 0, 1))
    if side_dir == ("post" if kind in ("upper_arm",) else "ant" if kind in ("calf",) else "lat") and flex: v = v - .08 * flex * np.sin(np.pi * t)
    if S.get("joint_slim", True): v = v * (1 - .15 * pen.smoothstep(.82, 1.0, t))    # joints harder and narrower than the flesh ([B] p28)
    if fat > 0: v = v + .05 * fat
    ref = S[RIG_NORM[kind]]; v0 = _BONE_REF_WIDTH[kind]
    return v * (ref / v0) * (S.get("volume_mult", 1.0))


def _ring(c, xax, zax, rx0, rx1, rz0, rz1, cos, sin):
    """one cross-section ring: rx0 on +x, rx1 on -x, rz0 on +z, rz1 on -z"""
    rx = np.where(cos >= 0, rx0, rx1); rz = np.where(sin >= 0, rz0, rz1)
    return c[None] + xax[None] * (cos * rx)[:, None] + zax[None] * (sin * rz)[:, None]


def _thetas(m=36):
    th = np.linspace(0, 2 * math.pi, m, endpoint=False); return np.cos(th), np.sin(th)


def _loft_limb(a, b, R, kind, S, side, flex=0.0, tstations=None, xmul=1.0, muscle=None):
    """rings around bone a->b. x axis = outward (lateral) for this side, z axis = anterior. -> (N, M, 3)"""
    a = np.asarray(a, float); b = np.asarray(b, float); s = 1.0 if side == "l" else -1.0; lat = R @ np.array([s, 0, 0.0]); ant = R @ np.array([0, 0, 1.0])
    ts = np.linspace(0, 1, 26) if tstations is None else np.asarray(tstations); c_, s_ = _thetas()
    out = []
    p = {d: limb_profile(kind, ts, S, flex, muscle, d) * xmul for d in ("lat", "med", "ant", "post")}
    if kind == "thigh":   # the outer thigh starts flush with the hip (one line from hip into thigh, bodies.md women rule; comics p17 outer leg line and love handle start from the same hip point): the top ring is cut to the pelvis width, the leg joins the pelvis mass
        k0 = (S["hip_outer"] - S["hip_joint"]) / max(1e-6, float(p["lat"][0]))
        p["lat"] = p["lat"] * (min(1.0, k0) + (1 - min(1.0, k0)) * pen.smoothstep(0.0, .2, ts))
    for i, t in enumerate(ts):
        c = a + (b - a) * t
        out.append(_ring(c, lat, ant, p["lat"][i], p["med"][i], p["ant"][i], p["post"][i], c_, s_))
    return np.asarray(out)


def _ellipsoid(c, Rax, rx, ry, rz, nlat=16, nlon=30):
    """(N, M, 3) rings of an ellipsoid: a stack of rings like the lofts (so it is one mesh type)"""
    c = np.asarray(c, float); out = []
    cos, sin = _thetas(nlon)
    for la in np.linspace(-math.pi / 2, math.pi / 2, nlat):
        y = ry * math.sin(la); k = math.cos(la)
        pts = np.c_[rx * k * cos, np.full_like(cos, y), rz * k * sin]
        out.append(c[None] + (Rax @ pts.T).T)
    return np.asarray(out)


def _frame_blend(R0, R1, t):
    M = np.asarray(R0) * (1 - t) + np.asarray(R1) * t; u, _, v = np.linalg.svd(M); return u @ v


def _project_mesh(M, rig, hu):
    """(N, M, 3) in hu -> (N, M, 2) canvas xy, (N, M) depth (hu, + toward the viewer)"""
    cam = rig["camera"]; R = _Rx(cam["pitch"]); root = np.asarray(cam["root"], float); lens = cam["lens"]
    q = np.einsum("ij,nmj->nmi", R, M); z = q[..., 2]
    k = (lens / np.maximum(lens - z, .2)) if lens else 1.0
    xy = np.stack([root[0] + q[..., 0] * hu * k, root[1] - q[..., 1] * hu * k], axis=-1)
    return xy, z


def _hull_union(xy):
    """silhouette of one mesh: union of the convex hulls of consecutive rings (a closed loft outline with its end caps)"""
    hulls = []
    for i in range(len(xy) - 1):
        pts = np.vstack([xy[i], xy[i + 1]]); g = MultiPoint([tuple(p) for p in pts]).convex_hull
        if g.geom_type == "Polygon" and g.area > 1e-6: hulls.append(g)
    if not hulls: return None
    u = unary_union(hulls)
    return u.buffer(0)


def _largest(g):
    if g is None: return None
    if g.geom_type == "Polygon": return g
    gs = [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]
    return max(gs, key=lambda p: p.area) if gs else None


def _organic(g, hu, sigma=.05):
    """a polygon's outline with its facets smoothed along arclength: union-of-hulls polygons have straight runs and steps at ring pairs that a hand would never draw"""
    if g is None or g.is_empty: return g
    g = _largest(g); pts = np.asarray(pen.resample(list(g.exterior.coords), max(.3, hu * .03), closed=True)[0]); n = len(pts)
    if n < 8: return g
    w = max(1.0, sigma * hu / max(.3, hu * .03)); x = np.arange(n); k = np.minimum(x, n - x); gk = np.exp(-.5 * (k / w) ** 2); gk /= gk.sum()
    fx = np.fft.ifft(np.fft.fft(pts[:, 0]) * np.fft.fft(gk)).real; fy = np.fft.ifft(np.fft.fft(pts[:, 1]) * np.fft.fft(gk)).real
    return Polygon(np.c_[fx, fy]).buffer(0)


def _interp_stations(st, n):
    """densify (pos, R, w, ant, post) stations: positions Catmull-Rom through the given centres, radii linear then lightly filtered, frames blended"""
    k = len(st); us = np.linspace(0, k - 1, n)
    P = [tuple(q[0]) for q in st]
    # Catmull-Rom through 3D points
    def cr(u):
        i = min(k - 2, int(math.floor(u))); t = u - i; p0 = np.asarray(st[max(0, i - 1)][0], float); p1 = np.asarray(st[i][0], float); p2 = np.asarray(st[i + 1][0], float); p3 = np.asarray(st[min(k - 1, i + 2)][0], float)
        return .5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)
    radii = np.asarray([[q[2], q[3], q[4]] for q in st], float); R_ = [np.asarray(q[1]) for q in st]
    pts = []; frames = []; rad = np.c_[[np.interp(us, np.arange(k), radii[:, c]) for c in range(3)]].T
    win = np.exp(-.5 * (np.arange(-3, 4) / 1.1) ** 2); win /= win.sum()
    for c in range(3): rad[:, c] = np.convolve(np.pad(rad[:, c], 3, mode="edge"), win, mode="valid")
    for u in us:
        i = min(k - 2, int(math.floor(u))); pts.append(cr(u)); frames.append(_frame_blend(R_[i], R_[i + 1], u - i))
    return [(pts[i], frames[i], float(rad[i, 0]), float(rad[i, 1]), float(rad[i, 2])) for i in range(n)]


def rig_parts(F, overrides=None):
    """F (a figure dict from pose_rig) -> {part: {"poly", "meshes", "z", "joint": parent_contact, "kind", "side"}}. Pure geometry; no drawing."""
    meta = F["meta"]; rig = meta["rig"]; hu = meta["hu"]
    S = dict(rig["surface"], parts=dict(rig.get("parts_override") or {}, **(overrides or {})))
    j3 = {k: np.asarray(v, float) for k, v in rig["joints3d"].items()}; frames = {k: np.asarray(v, float) for k, v in rig["frames"].items()}; L = rig["lengths"]
    parts = {}
    def add(name, meshes, kind, side=None, parent=None, joint=None, smooth=.05):
        xy = [ _project_mesh(M, rig, hu) for M in meshes]
        polys = [_hull_union(p[0]) for p in xy]; polys = [p for p in polys if p is not None]
        poly = _organic(_largest(unary_union(polys).buffer(.15).buffer(-.15)), hu, smooth) if polys else None
        z = float(np.mean([q[1].mean() for q in xy]))
        parts[name] = {"poly": poly, "meshes": meshes, "kind": kind, "side": side, "parent": parent, "joint": joint, "z": z, "xy": xy, "polys": polys}
    def surf_for(name):
        return dict(S, volume_mult=float((S["parts"].get(name) or {}).get("scale", 1.0)), muscle=float((S["parts"].get(name) or {}).get("muscle", S["muscle"])), fat=float((S["parts"].get(name) or {}).get("fat", S["fat"])))
    Rp, Rw, Rc = frames["pelvis"], frames["waist"], frames["chest"]; Rn = frames["neck"]; Rh = frames["head"]
    P, W, N = j3["pelvis"], j3["waist"], j3["neck"]; c_, s_ = _thetas()
    Sx = surf_for("torso"); fat = Sx["fat"]; mus = Sx["muscle"]; female = S["sex"] == "f"
    hw = Sx["hip_outer"]; wa = Sx["waist"]; rb = Sx["rib"]
    comp, stre = float(rig.get("compress", 0)), float(rig.get("stretch", 0))
    # stations (bodies.md section 4: rib egg depth .75 width, pelvis egg height .9 hu; side-view S offsets): name, pos, frame, half-width, ant, post, lateral shape exponent left for the ring
    down = Rp @ np.array([0, -1.0, 0])
    def S_(t, a, b): return a + (b - a) * t
    # the compress/stretch trunk keeps area: widths grow as the trunk length falls (animation/principles squash_stretch_volume: width times height near constant, measured 1.00/.98 on a ball; applied to the belly only, estimated)
    k_vol = (L["abdomen"] / max(1e-6, np.linalg.norm(W - P))) if np.linalg.norm(W - P) > 1e-6 else 1.0
    k_w = 1.0 + .5 * (k_vol - 1.0)
    pel_d = hw * .52 + .06; rib_d = rb * .75; wst_d = wa * .78   # rib depth .75 of width (bodies.md section 4); pelvis deep .5 of the outer width (estimated: the side view reads about 0.9 H front to back with the glute mass, comics p21 and [M2] p71 side figures)
    stations = [
        (P + down * .42, Rp, Sx["hip_joint"] * .62, Sx["hip_joint"] * .55, Sx["hip_joint"] * .6),                  # crotch (TEMPLATES garments: 0.45 hu below the pelvis joint)
        (P + down * .18, Rp, hw * .96, pel_d * .92, pel_d * 1.12 + (.22 if female else .14) * .5),                 # hip / trochanter level; buttock out (side_s buttock_out_hu f .22 m .14)
        (P + (W - P) * .10, Rp, hw, pel_d, pel_d * 1.1),                                                            # widest
        (P + (W - P) * .55, _frame_blend(Rp, Rw, .5), (hw * .75 + wa * .25) * 1.0, pel_d * .82, pel_d * .92),     # iliac crest
        (W + (N - W) * -.02, Rw, wa * k_w, wst_d * k_w, (wst_d - .10) * k_w),                                      # waist; lumbar hollow
        (W + (N - W) * .25, _frame_blend(Rw, Rc, .45), (wa * .32 + rb * .68), wst_d * .9 + rib_d * .1, wst_d * .9 + rib_d * .1),   # lower ribs
        (W + (N - W) * .55, Rc, rb, rib_d + .08, rib_d),                                                          # ribs: chest peak forward (side_s chest_peak_fwd .15, half applied here, half by the bust/pec masses)
        (W + (N - W) * .80, Rc, rb * .98, rib_d * .9, rib_d * .95),                                                # armpit line
        (W + (N - W) * .95, Rc, S["sh_joint"] * .70, rib_d * .55, rib_d * .55),                                   # clavicle plane
        (W + (N - W) * 1.02, Rc, Sx["neck"] * 1.2, Sx["neck"] * .92, Sx["neck"] * 1.05),                          # base of neck; trapezius
    ]
    # side bend: compressed side bulges (bodies.md section 4 paired stretch/squash; comics p22: weight side crunched)
    side_bend = float(np.clip(rig["limits"][-3]["value"] if False else 0.0, -60, 60))
    torso = []
    for pos, Rm, w, ant, post in _interp_stations(stations, 40):
        xax = Rm @ np.array([1.0, 0, 0]); zax = Rm @ np.array([0, 0, 1.0])
        torso.append(_ring(pos, xax, zax, w, w, ant, post, c_, s_))
    M_torso = np.asarray(torso)
    # masses tied to the torso: glutes, bust/pecs, belly, trapezius wedges (attachment rules comics/anatomy.json; masses and sizes estimated)
    extra = []
    bk = Rp @ np.array([0, 0, -1.0]); lat_p = Rp @ np.array([1.0, 0, 0])
    gw = hw * .50; gr = (.30 + .10 * fat) * (1.1 if female else .95)
    for sgn in (1, -1):
        extra.append(_ellipsoid(P + lat_p * sgn * gw * .95 + bk * (pel_d * .62) + down * .22, Rp, gw * 1.02, gr * 1.25, gr, nlat=12, nlon=24))   # gluteal mass, flush with the pelvis loft (side_s buttock_out_hu: f .22, m .14, not more)
    ribc = W + (N - W) * .58; front = Rc @ np.array([0, 0, 1.0]); lat_c = Rc @ np.array([1.0, 0, 0]); up_c = Rc @ np.array([0, 1.0, 0])
    if S.get("bust", 0) > 0:   # bust: ovals at the rib-cage mid height, tilted outward, never hanging straight (comics/construction.json p16); gain with fat (p67-68)
        b_ = S["bust"]; rx, ry, rz = b_ * 1.8 + .05 * fat, b_ * 1.5, b_ * 1.45 + .06 * fat
        for sgn in (1, -1):
            cc = ribc + lat_c * sgn * rb * .46 + front * (rib_d + rz * .25) - up_c * .08
            extra.append(_ellipsoid(cc, Rc @ _Rz(sgn * 8), rx, ry, rz, nlat=12, nlon=24))
    else:
        for sgn in (1, -1):   # pectoral: from the sternum across to the humerus, drawn by the group-1 marks; a low mass to bulge the chest with muscle (comics p46)
            rx, ry, rz = rb * .46, rb * .38, .06 + .12 * mus
            extra.append(_ellipsoid(W + (N - W) * .68 + lat_c * sgn * rb * .44 + front * (rib_d * .78 + rz * .3), Rc, rx, ry, rz, nlat=10, nlon=22))
    if fat > .3:   # belly fat carried front and low on men, hips on women (comics p67); estimated size
        bf = .3 * fat * (1.0 if not female else .5)
        extra.append(_ellipsoid(W + (N - W) * -.18 + Rw @ np.array([0, 0, 1.0]) * (wst_d * .7 + bf * .3), Rw, wa * (.88 + .08 * fat), .62, bf + wst_d * .5, nlat=12, nlon=24))
    for sgn in (1, -1):   # trapezius wedge neck -> shoulder (two diagonals from neck to upper arm, comics p16)
        sh = j3["sh_l" if sgn > 0 else "sh_r"]; nb = N + (N - W) * .08 + lat_c * sgn * Sx["neck"] * .95
        extra.append(_ellipsoid((nb * .55 + sh * .45), Rc @ _Rz(-sgn * 14), np.linalg.norm(sh - nb) * .55, .2 + .08 * mus, rib_d * .4, nlat=10, nlon=20))
    add("torso", [M_torso] + extra, "torso", joint="pelvis", smooth=.04)
    if F.get("no_ext") and abs(float(meta.get("yaw", {}).get("pelvis", 0.0))) <= 32:      # level 2, near-front pelvis: the torso loft's rounded bottom is the outline of a rear. Cut it to the groin V (hip -> crotch -> hip; the thighs carry the form below it)
        (hl_xy, _), (hr_xy, _), (cr_xy, _) = [(q[0][0, 0], q[1]) for q in (_project_mesh(j3["hip_l"][None, None], rig, hu), _project_mesh(j3["hip_r"][None, None], rig, hu), _project_mesh(((j3["hip_l"] + j3["hip_r"]) / 2 + down * .28)[None, None], rig, hu))]
        hl_xy, hr_xy, cr_xy = map(lambda p: np.asarray(p, float), (hl_xy, hr_xy, cr_xy)); sx = 1.0 if hl_xy[0] < hr_xy[0] else -1.0
        away = Polygon([tuple(hl_xy), tuple(cr_xy), tuple(hr_xy), tuple(hr_xy + np.array([sx * hu * 2, hu * .05])), tuple(hr_xy + np.array([sx * hu * 2, hu * 3])), tuple(hl_xy + np.array([-sx * hu * 2, hu * 3])), tuple(hl_xy + np.array([-sx * hu * 2, hu * .05]))]).buffer(0)
        cutp = parts["torso"]["poly"].difference(away)
        if not cutp.is_empty: parts["torso"]["poly"] = _largest(cutp) if cutp.geom_type != "Polygon" else cutp
    # neck: pit -> chin
    Sn = surf_for("neck"); nr = Sn["neck"]
    ts = np.linspace(0, 1, 10); ch = j3["chin"]; c0 = N + (N - W) * -.12
    Nm = []
    for t in ts:
        c = c0 + (ch + (Rh @ np.array([0, .04, -.05])) - c0) * t
        rr = nr * (1 - .14 * t)
        xax = _frame_blend(Rc, Rn, min(1, t * 1.4)) @ np.array([1.0, 0, 0]); zax = _frame_blend(Rc, Rn, min(1, t * 1.4)) @ np.array([0, 0, 1.0])
        Nm.append(_ring(c, xax, zax, rr, rr, rr * .92, rr * 1.08, c_, s_))
    add("neck", [np.asarray(Nm)], "neck", parent="torso", joint="neck")
    # head: cranium + jaw ellipsoids as one hulled form
    hc = j3["head_c"]; up = Rh @ np.array([0, 1.0, 0]); hf = Rh @ np.array([0, 0, 1.0]); hx = Rh @ np.array([1.0, 0, 0])
    w_ = .35   # head half-width in H: comics/heads ~0.68 H wide
    cran = _ellipsoid(hc + up * .05 + hf * .0, Rh, w_ * 1.04, .50, .44, nlat=16, nlon=30)
    jaw = _ellipsoid(hc - up * .22 + hf * .10, Rh, w_ * .78, .30, .30, nlat=14, nlon=28)
    parts_head = [cran, jaw]
    add("head", parts_head, "head", parent="neck", joint="neck")
    h = parts["head"]; xy_all = np.vstack([p.reshape(-1, 2) for p in [ _project_mesh(M, rig, hu)[0] for M in parts_head]])
    h["poly"] = _largest(MultiPoint([tuple(p) for p in xy_all]).convex_hull).buffer(0)    # the head silhouette is convex: cranium hulled with the jaw
    # arms
    for side, s in (("l", 1.0), ("r", -1.0)):
        name = f"arm_{side}"; Sa = surf_for(name); Ru, Rf, Rh_ = frames[f"upper_arm_{side}"], frames[f"forearm_{side}"], frames[f"hand_{side}"]
        sh, el, wr = j3[f"sh_{side}"], j3[f"el_{side}"], j3[f"wr_{side}"]
        bend = float(np.linalg.norm(np.cross(Ru @ np.array([0, -1.0, 0]), Rf @ np.array([0, -1.0, 0]))))
        flex_m = float((S["parts"].get(name) or {}).get("flex", bend * .8))
        Mua = _loft_limb(sh, el, Ru, "upper_arm", Sa, side, flex=flex_m)
        Mfa = _loft_limb(el, wr, Rf, "forearm", Sa, side, flex=bend * .4)
        elbow_r = float(limb_profile("upper_arm", .96, Sa, 0.0, None, "lat") * .86)
        Eball = _ellipsoid(el, Ru, elbow_r, elbow_r * 1.05, elbow_r * .96, nlat=10, nlon=20)
        # deltoid: shoulder cap reaching halfway down the upper arm (comics construction p19); three-part mass treated as one, drawn over the pec and biceps (p47)
        ua_len = L["upper_arm"]; lat = Ru @ np.array([s, 0, 0.0]); deltr = max(S["sh_outer"] - S["sh_joint"], Sa["upper_arm"] * (1.05 + .25 * Sa["muscle"]))
        Delt = _ellipsoid(sh + Ru @ np.array([0, -ua_len * .28, 0.0]) + lat * deltr * .12, Ru @ _Rz(s * 10), deltr * .98, ua_len * .36, deltr * .96, nlat=14, nlon=26)
        scale = float((S["parts"].get(name) or {}).get("scale", 1.0))
        # hand: mitten block (construction only; finger construction is the hands phase)
        Hdir = Rh_ @ np.array([0, -1.0, 0]); hl = Rh_ @ np.array([s, 0, 0.0]); hb = Rh_ @ np.array([0, 0, -1.0]); HL = L["hand"]; hs = (Sa["upper_arm"] / .2) ** .35
        ring_h = []
        for t, rx_, rz_ in [(0, .12, .08), (.18, .14, .075), (.46, .205, .06), (.72, .185, .05), (1.0, .11, .025)]:
            ring_h.append(_ring(wr + Hdir * HL * t, hl, hb, rx_ * hs, rx_ * hs, rz_ * hs, rz_ * hs * 1.2, c_, s_))
        Thumb = _ellipsoid(wr + Hdir * HL * .34 + hl * .17 * hs, Rh_ @ _Rz(s * 28), .11 * hs, .19, .08 * hs, nlat=8, nlon=16)
        joint_w = Sa["upper_arm"] * .62
        Wball = _ellipsoid(wr, Rf, joint_w, joint_w * .85, joint_w * .75, nlat=8, nlon=16)
        add(name, [Mua, Mfa, Eball, Delt, Wball] if F.get("no_ext") else [Mua, Mfa, Eball, Delt, np.asarray(ring_h), Thumb, Wball], "arm", side, parent="torso", joint=f"sh_{side}", smooth=.06)
        parts[name]["lofts"] = {"upper": Mua, "forearm": Mfa}; parts[name]["joint_r"] = deltr * 1.05
        parts[name]["scale"] = scale
    # legs
    for side, s in (("l", 1.0), ("r", -1.0)):
        name = f"leg_{side}"; Sl = surf_for(name); Rt, Rs, Rft = frames[f"thigh_{side}"], frames[f"shin_{side}"], frames[f"foot_{side}"]
        hip, kn, an = j3[f"hip_{side}"], j3[f"kn_{side}"], j3[f"an_{side}"]
        bend = float(np.linalg.norm(np.cross(Rt @ np.array([0, -1.0, 0]), Rs @ np.array([0, -1.0, 0]))))
        flex_m = float((S["parts"].get(name) or {}).get("flex", bend * .7))
        Mth = _loft_limb(hip, kn, Rt, "thigh", Sl, side, flex=flex_m)
        Mca = _loft_limb(kn, an, Rs, "calf", Sl, side, flex=bend * .6)
        kr = float(limb_profile("thigh", .98, Sl, 0.0, None, "lat")) * .98
        Kball = _ellipsoid(kn + Rt @ np.array([0, 0, .04]), Rt, kr, kr * 1.1, kr * 1.02, nlat=12, nlon=24)   # knee block; patella marked by the kneecap line
        ank_r = float(limb_profile("calf", .98, Sl, 0.0, None, "lat") * .9)
        Aball = _ellipsoid(an, Rs, ank_r, ank_r * 1.15, ank_r * 1.05, nlat=8, nlon=16)
        # foot: rings along the foot axis; y is up in the foot frame, the sole sits L['sole'] below the ankle (bodies.md section 9 foot rules; comics p75 heights)
        F_ = L["foot"]; sole = L["sole"]; fsx = S["foot"] / 1.0
        rings = []; xax = Rft @ np.array([1.0, 0, 0]); yax = Rft @ np.array([0, 1.0, 0]); zax = Rft @ np.array([0, 0, 1.0])
        for zz, yy, rx_, ru, rd in [(-.24 * F_, -sole + .14, .13, .13, .14), (-.1 * F_, -sole + .17, .14, .2, .16), (.12 * F_, -sole + .17, .16, .19, .17),
                                    (.45 * F_, -sole + .11, .205, .11, .11), (.75 * F_, -sole + .075, .19, .075, .075), (.86 * F_, -sole + .05, .13, .05, .05)]:
            rings.append(_ring(an + zax * zz + yax * yy, xax, yax, rx_ * fsx, rx_ * fsx, ru * fsx, rd * fsx, c_, s_))
        add(name, [Mth, Mca, Kball, Aball] if F.get("no_ext") else [Mth, Mca, Kball, Aball, np.asarray(rings)], "leg", side, parent="torso", joint=f"hip_{side}", smooth=.06)
        parts[name]["lofts"] = {"thigh": Mth, "calf": Mca}; parts[name]["joint_r"] = float(limb_profile("thigh", 0, Sl, 0.0, None, "lat")) * 1.2
    # thicken-with-attachment: override `scale` on a part keeps the proximal cross-section joined (the loft is around the bone, so the joint stays at the joint)
    order = sorted(parts, key=lambda n: parts[n]["z"])
    return {"parts": parts, "order": order}


def rig_shade(meshes, rig, hu, light, term=.1):
    """the form shadow of a set of meshes: quads that face the viewer and turn away from the light, unioned. light: the 2D light direction of the document"""
    lx, ly = light; L3 = _norm(np.array([lx, -ly, .55]))
    cam = rig["camera"]; R = _Rx(cam["pitch"])
    quads = []
    for M in meshes:
        Mc = np.einsum("ij,nmj->nmi", R, M); xy, _ = _project_mesh(M, rig, hu)
        axis = Mc.mean(axis=1)
        n = M.shape[0]; m = M.shape[1]
        for i in range(n - 1):
            for j in range(m):
                j2 = (j + 1) % m
                a, b, c, d = Mc[i, j], Mc[i, j2], Mc[i + 1, j2], Mc[i + 1, j]
                nv = np.cross(c - a, d - b); ln = float(np.linalg.norm(nv))
                if ln < 1e-9: continue
                nv /= ln; ctr = (a + b + c + d) / 4
                if nv @ (ctr - (axis[i] + axis[i + 1]) / 2) < 0: nv = -nv
                if nv[2] <= .02: continue
                if nv @ L3 < term:
                    q = Polygon([tuple(xy[i, j]), tuple(xy[i, j2]), tuple(xy[i + 1, j2]), tuple(xy[i + 1, j])])
                    if q.is_valid and q.area > 1e-3: quads.append(q)
                    elif q.area > 1e-3: quads.append(q.buffer(0))
    if not quads: return None
    u = unary_union(quads)
    return u


def rig_surface_mark(mesh, u, theta, rig, hu):
    """a point on a loft mesh: station u (0..1 along the rings), angle theta -> (xy, depth, facing>0). theta in degrees around the ring (0 = +x axis of the ring)."""
    M = np.asarray(mesh); n, m = M.shape[0], M.shape[1]
    uu = max(0.0, min(1.0, float(u))) * (n - 1); i0 = int(min(n - 2, math.floor(uu))); fu = uu - i0
    th = (float(theta) % 360.0) / 360.0 * m; j0 = int(math.floor(th)) % m; ft = th - math.floor(th); j1 = (j0 + 1) % m
    p = lambda i, j: M[i, j]
    q = (p(i0, j0) * (1 - ft) + p(i0, j1) * ft) * (1 - fu) + (p(i0 + 1, j0) * (1 - ft) + p(i0 + 1, j1) * ft) * fu
    xy, z = _project_mesh(q[None, None], rig, hu)
    return xy[0, 0], float(z[0, 0])


RIG_DOC = """rig (Phase 7): add "rig": {...} to a figure op (absent = the legacy 2D pose). Every value is optional; angles in degrees; +x = the character's left, +z = forward, side l/r = the character's left/right.
 yaw (+ turns the front toward image right), pitch (+ camera above), roll, lens (perspective f in hu: 12 normal, 6 dramatic; absent = orthographic), plant: true + ground_y (root y solved so the feet stand on it)
 pelvis {bend, hike (+ raises the left hip), twist}, spine {bend, side, twist}, neck {bend, side, turn}, head {bend, side, turn}, pelvic_tilt (0..1: bodies.md build forward tilt)
 arm_l|r {flex (+ forward), abduct (+ out), rotate (+ external), elbow, pronate, wrist_flex, wrist_dev}, girdle_l|r {elevate, protract} (default derived from arm elevation)
 leg_l|r {flex, abduct, rotate, knee}, foot_l|r {flex (+ toes up), out, flat}
 stance {type: contrapposto|walk|run|crouch|leap|lunge|seated|recline|kneel, weight: l|r, lead: l|r, amount}: fills the values above; explicit keys override them
 reach {hand_l|hand_r|foot_l|foot_r: {to: [x, y, z] hu from the pelvis, hint: [x, y, z]}}: two-bone 3D IK
 secondary [{chain: arm_r, pts: [[x, y] mid, [x, y] end]}]: secondary line of action driving a limb (canvas points); primary line: "gesture": {"pts": [...]} on the figure op
 contacts [{part: foot_l|hand_r|elbow_l|knee_r|pelvis, on: ground|seat|name}], airborne: true (no support expected)
 skeleton {scale: {thigh: 1.05, ...}}: bone-only change; surface {volume, muscle, fat, rib, waist, ..., parts: {arm_r: {scale, muscle, flex}}}: surface-only change, bones never move
 exceptions [names of limit/check codes that are deliberate, e.g. \"elbow_l\", \"RIG_PROPORTION\"]: kept and honoured by checks (a declared stylisation)
 compress/stretch 0..1: shorten/lengthen the abdomen only with volume kept (crouch, leap)"""
