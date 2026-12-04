"""Hands and feet as 3D constructions drawn with real curves (Phase 10; pure geometry, no document state).

A hand is solved in a local frame: r toward the thumb side, f along the fingers, d out of the back of the hand (units L = wrist to middle tip).
From the frame F, I, B and the wrist a hand can be placed anywhere: standalone at a canvas point, on a rig figure, around a prop.
Everything visible comes from `plan_hand` / `plan_foot`: a depth-sorted list of forms, each a shapely polygon with an outline and marks;
handlers/hands.py turns those into `path` shapes and strokes.

Numbers (each with a source; `estimated` where no book measures it; no measurement comes from Mitch's staff photo, which was only looked at):
 templates/hand.json     palm .447 L, finger lengths, phalanx split, thumb, poses (bodies.md, A126, B43-44)
 DATA/hands SUMMARY      band fractions .29 .26 .235 .216, seams about 6 deg off the shaft, thumb crosses near 83 deg, tip at seam of bands 2 and 3
 DATA/hands_holding      PIP row within 5-12 deg of the bar, middle phalanx crosses at 75 deg, DIP nearly straight, PIP is where the bend lives, thumb over index and middle
 DATA/hands_mc           PIP row .88 of the MCP row width, thumb on top in 5 of 8, tip .26-.72 from PIP to fingertip, knuckle arc
 DATA/manga_big          MCP positions (hand143a,c: index .53/.45, middle .54/.47, ring .52/.42, pinky .41/.35) and the thumb reach
 refstudio               the MCP-PIP-DIP split of a closed grip is derived on the Blender mannequin (no book has a closed 21-point grip): `estimated`

Hands are drawn palm/back of the shaft first, then the finger bands, the fingertips and the thumb, sorted by 3D depth (Goldman draw order, DATA/hands recipe; hands-holding step list).
"""
import json, math, os
import numpy as np
from shapely.geometry import LineString, MultiLineString, MultiPoint, Point, Polygon
from shapely.affinity import translate
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
_T = {}


def tpl(name):
    if name not in _T:
        with open(os.path.join(HERE, "templates", f"{name}.json")) as f: _T[name] = json.load(f)["data"]
    return _T[name]


# ----------------------------------------------------------------------------------------------- constants (units: L, wrist to middle tip)
FINGERS = ("index", "middle", "ring", "pinky")
TPL_KEY = {"index": "i", "middle": "m", "ring": "r", "pinky": "l"}
# MCP row: manga_big hand143a/c averaged and softened (r across, f along). pinky f .75 of the middle's is the book figure; .82 used because .75 reads as a broken pinky at drawing sizes (estimated).
MCP = {"index": (.170, .435), "middle": (.052, .447), "ring": (-.066, .430), "pinky": (-.175, .367)}
FINGER_LEN = {"index": .471, "middle": .553, "ring": .502, "pinky": .337}   # templates/hand.json (B43)
PHALANX = (.41, .32, .28)                                                    # templates/hand.json phalanx_split, normalised below
FINGER_R = {"index": .0625, "middle": .065, "ring": .06, "pinky": .0525}     # half of weapons.HAND finger_w_L (estimated from grips n=11); little .85 (hand.json)
TAPER = (1.0, .92, .80, .70)                                                 # radius at MCP, PIP, DIP, tip: taper_tip .8 and seg12 equal width (hand.json); tip end .70 estimated
THUMB_CMC = (.190, .125, -.06)                                               # hand143a thumb_mcp and CMC direction; estimated
THUMB_LEN = (.24, .148, .122)                                                # meta .26 from hand143a; prox+dist .30 = mcp_to_tip_measured (hand.json n=2)
THUMB_R = (.092, .076, .068, .052)                                           # estimated, thumb prox width near .16 L
PALM_W, PALM_T = .42, .076                                                   # knuckle width .44 m / .40 f (B43); half-thickness .17 * palm length, as refstudio (estimated)
WRIST_W = .36                                                                # .85 * knuckle width (hand.json)
GRIP_BANDS = (.29, .26, .235, .216)                                          # DATA/hands SUMMARY n=3
GRIP_STACK = .48                                                             # sum of finger widths along the shaft (weapons.HAND .125+.13+.12+.105)
PIP_CONVERGE = .88                                                           # DATA/hands_mc p23 PIP row / MCP row
DIP_K, DIP_CAP = .35, 25.0                                                   # DATA/hands_holding + hands_mc: DIP couples about .35 of PIP, capped at 25 deg
GRIP_F = .367                                                                # shaft centre along the palm, .82 of palm length (refstudio do_grip, derived on the mannequin: estimated)
GRIP_OBLIQUE = 12.0                                                          # shaft crosses the palm diagonally; refstudio default, estimated
THUMB_LAND = (.26, .72)                                                      # DATA/hands_mc: tip from PIP to fingertip, median .61, n=3
HAND_LOD = (26.0, 58.0)                                                      # L in canvas pixels: below the first the hand is one mass, below the second no nails or creases (estimated from looking at the review crops)


def poses():
    P = dict(tpl("hand")["poses"])
    P.setdefault("clasped", {"curl": {"i": [35, 60, 25], "m": [40, 60, 25], "r": [40, 62, 25], "l": [45, 65, 25]}, "spread": [-3, 0, 2, 4], "thumb": [30, 35, 25]})   # estimated: interlaced fingers, DATA/hands construction
    P.setdefault("grip", {"thumb": [20, 30, 20]})
    return P


# ----------------------------------------------------------------------------------------------- vector helpers
def _u(v):
    v = np.asarray(v, float); n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _Rax(axis, deg):
    """Rodrigues rotation matrix about a unit axis"""
    a = _u(axis); t = math.radians(deg); c, s = math.cos(t), math.sin(t); x, y, z = a
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


def frame_check(F, I, B, side):
    """I x F = B on a left hand, -B on a right hand (the rig's frames and refstudio both obey this)"""
    B2 = np.cross(I, F) * (1 if side == "l" else -1)
    return float(np.dot(_u(B2), _u(B)))


# ----------------------------------------------------------------------------------------------- local skeleton
def _base_dir(spread_deg):
    """finger straight line in the palm plane; + spread leans toward the little finger (templates/hand.json poses)"""
    return np.array([-math.sin(math.radians(spread_deg)), math.cos(math.radians(spread_deg)), 0.0])


def _hinge(d0):
    """curl axis of a straight finger: positive rotation folds it toward the palm (-d)"""
    return -_u(np.cross(d0, np.array([0, 0, 1.0])))


def _lengths(finger):
    s = sum(PHALANX); L = FINGER_LEN[finger]
    return [L * p / s for p in PHALANX]


def _fk(p0, d0, hinge, lens, curls):
    pts = [np.asarray(p0, float)]; a = 0.0; dirs = []
    for ln, c in zip(lens, curls):
        a += c; d = _Rax(hinge, a) @ d0; dirs.append(d); pts.append(pts[-1] + d * ln)
    return pts, dirs


def finger_chain(finger, spread=0.0, curls=(0.0, 0.0, 0.0), radii=None):
    r, f = MCP[finger]; p0 = (r, f, 0.0); d0 = _base_dir(spread)
    h = _hinge(d0); pts, dirs = _fk(p0, d0, h, _lengths(finger), curls)
    return {"pts": pts, "dirs": dirs, "dorsal": [_u(np.cross(d, h)) for d in dirs], "radii": [(radii or FINGER_R[finger]) * t for t in TAPER], "name": finger}


def thumb_chain(thumb=(35, 10, 10)):
    a, mcp_b, ip_b = thumb
    d0 = _u([math.sin(math.radians(a)), math.cos(math.radians(a)), -.30])
    h = _u(np.cross(d0, [0.1, 0.0, 1.0]))    # the thumb's own hinge lies across its nail, folding toward the fingers
    if h[0] < 0: h = -h
    p = np.asarray(THUMB_CMC, float); pts = [p]; dirs = [d0]; ang = 0.0
    for ln, c in zip(THUMB_LEN, (0.0, mcp_b, ip_b)):
        ang += c; d = _Rax(h, -ang) @ d0; dirs.append(d); pts.append(pts[-1] + d * ln)
    return {"pts": pts, "dirs": dirs[1:], "dorsal": [_u(np.cross(h, d)) for d in dirs[1:]], "radii": list(THUMB_R), "name": "thumb"}


def hand_rest(pose="relaxed", curl_over=None, spread_over=None, thumb_over=None):
    P = poses()
    if pose not in P: raise ValueError(f"unknown hand pose '{pose}'; use one of {sorted(P)}")
    p = P[pose]; spreads = spread_over or p.get("spread", [0, 0, 0, 0]); chains = {}
    for k, fn in enumerate(FINGERS):
        curls = (curl_over or {}).get(TPL_KEY[fn], p.get("curl", {}).get(TPL_KEY[fn], [0, 0, 0]))
        chains[fn] = finger_chain(fn, spreads[k], curls)
    chains["thumb"] = thumb_chain(thumb_over or p.get("thumb", [35, 10, 10]))
    return chains


# ----------------------------------------------------------------------------------------------- grip solver
def _radial(p, c, u): v = p - c; return v - u * np.dot(v, u)


def solve_grip(R, oblique=None, hand_L=1.0, thumb="wrap", thumb_lands=None, compress=.15):
    """close the hand around a cylinder of radius R (in L). Local coordinates (r, f, d); the shaft runs across the palm.
    Returns chains and a report. MCP and PIP are searched jointly per finger; the DIP couples at .35 of PIP capped at 25 (DATA/hands_holding);
    a solution must touch without any joint inside the shaft, and among those the one with the most PIP bend and wrap wins (estimated weights: PIP where the bend lives)."""
    ob = GRIP_OBLIQUE if oblique is None else float(oblique)
    s, c = math.sin(math.radians(ob)), math.cos(math.radians(ob))
    u = np.array([c, s, 0.0])                                  # shaft direction in the hand: toward the thumb side and toward the fingers
    C = np.array([0.0, GRIP_F, -(PALM_T + R)])                 # shaft centre
    h = -_u(u)                                                 # fingers fold around the shaft axis
    if np.dot(h, _hinge(_base_dir(0.0))) < 0: h = -h
    # finger bands packed along the shaft: stations by band fractions (DATA/hands SUMMARY n=3); radii and PIP stations follow
    widths = [b * GRIP_STACK for b in GRIP_BANDS]; pos = np.cumsum([0.0] + widths); span = pos[-1]
    stack = span / 2 - pos[:-1] - np.array(widths) / 2     # index at the thumb end of the stack (u points toward the thumb side)
    chains = {}; rep = {"fingers": {}, "shaft": {"C": C.tolist(), "u": u.tolist(), "R": R}, "stack": stack.tolist(), "band_fractions": list(GRIP_BANDS), "source": "joints estimated (refstudio + books)"}
    for k, fn in enumerate(FINGERS):
        rmcp, fmcp = MCP[fn]; lens = _lengths(fn); r0 = widths[k] / 2
        # PIP row is .88 of the MCP row width (DATA/hands_mc): PIP station interpolates between the MCP's own r and its band station
        pip_r = rmcp * PIP_CONVERGE * .5 + stack[k] * .5 * (1.0 if rmcp * stack[k] >= 0 else .8) * 2 * .5
        pip_r = rmcp * PIP_CONVERGE + (stack[k] - rmcp * PIP_CONVERGE) * .35   # estimated blend: the band order holds, the row converges
        # base direction: from the MCP toward the PIP station, staying perpendicular to the hinge
        dx = (pip_r - rmcp); d0 = _u(np.array([dx, lens[0] * .95, 0.0])); d0 = _u(d0 - h * np.dot(d0, h))
        P0 = np.array([rmcp, fmcp, 0.0])
        ms, ps = np.arange(0.0, 110.0, 1.5), np.arange(0.0, 132.0, 1.5); best = None
        rt = R + r0 * TAPER[3] * (1 - compress * .6)              # centre radius at the tip (pads compress on contact, hands2 p41): estimated
        for m in ms:
            for pp in ps:
                di = min(DIP_CAP, pp * DIP_K); pts, _ = _fk(P0, d0, h, lens, (m, pp, di)); rs = [np.linalg.norm(_radial(q, C, u)) for q in pts]
                mids = [np.linalg.norm(_radial((pts[i] + pts[i + 1]) / 2, C, u)) for i in range(3)]
                rr = [r0 * t for t in TAPER]; clr = min(min(rs[j] - (R + rr[j] * .6) for j in range(1, 4)), min(mids[j] - (R + rr[j] * .6) for j in range(3)))
                gap = rs[3] - rt
                ok = abs(gap) <= r0 * .35 and clr >= -1e-3
                ang = float(np.degrees(np.arccos(np.clip(np.dot(_u(_radial(pts[3], C, u)), _u(_radial(P0, C, u))), -1, 1))))
                # PIP-led curl (PIP estimated 90-125 for a closed hand, hands_holding p; MCP held under PIP)
                score = (ang - 1.0 * max(0.0, m - pp) - .45 * max(0.0, 90.0 - pp)) if ok else (-abs(gap) * 200 - max(0.0, -clr) * 200 - 400)
                if best is None or score > best[0]: best = (score, m, pp, di, gap, ok, ang)
        _, m, pp, di, gap, ok, ang = best
        pts, dirs = _fk(P0, d0, h, lens, (m, pp, di))
        chains[fn] = {"pts": pts, "dirs": dirs, "dorsal": [_u(np.cross(d, h)) for d in dirs], "radii": [r0 * t for t in TAPER], "name": fn}
        rep["fingers"][fn] = {"curl": [round(float(m), 1), round(float(pp), 1), round(float(di), 1)], "tip_gap": round(float(gap), 4), "contact": bool(ok), "wrap_deg": round(ang, 1), "pip_at": [round(float(x), 4) for x in pts[1]]}
    chains["thumb"] = _thumb_grip(chains, C, u, R, thumb, thumb_lands, rep)
    rep["pip_row_deg"] = _row_angle([chains[f]["pts"][1] for f in FINGERS], u)
    rep["wrap_deg"] = round(float(np.mean([rep["fingers"][f]["wrap_deg"] for f in FINGERS])), 1)
    return chains, rep


def _row_angle(pts, u):
    pts = np.asarray(pts); v = pts[0] - pts[-1]; v = v - np.array([0, 0, 1.0]) * 0.0
    cs = abs(float(np.dot(_u(v), _u(u))))
    return round(math.degrees(math.acos(min(1.0, cs))), 2)


def _thumb_grip(ch, C, u, R, style, lands, rep):
    """the thumb from the far side of the palm, around the outside of the fingers, landing on top of the index and middle (DATA/hands, hands_holding, hands_mc).
    Solved by FABRIK with the joints kept outside the finger stack's outer radius so it never dives into the fingers."""
    r0 = max(c["radii"][1] for c in ch.values())
    chain = thumb_chain((20, 30, 20)); lens = list(THUMB_LEN); root = chain["pts"][0]
    Rt = R + r0 * 1.9                            # outer radius of the finger stack plus a contact gap (estimated: the thumb rides on the fingers, compressing a little)
    pip = (ch["index"]["pts"][1] + ch["middle"]["pts"][1]) / 2; tip = (ch["index"]["pts"][3] + ch["middle"]["pts"][3]) / 2
    if style == "along":   # thin rod: thumb beside the index, tip level with the index PIP row, no crossing (DATA/hands thin rod, n=1)
        p1 = ch["index"]["pts"][1]; targets = [p1 + u * (r0 * 1.2)]
    else:
        # the landing point sits on top of the index-middle gap, 0.26-0.72 along from PIP to fingertip when the thumb reaches (DATA/hands_mc n=3); on a thick shaft it settles nearer the fingertip (reach limit, estimated)
        f0 = float(lands) if lands is not None else .6
        targets = []
        for f in dict.fromkeys([f0, max(f0, .72), .85, .95, 1.05]):
            t_ = pip + (tip - pip) * f; rad = _radial(t_, C, u)
            targets.append(C + u * np.dot(t_ - C, u) + _u(rad) * max(np.linalg.norm(rad) + r0 * 1.15, Rt * 1.02))
    best_P = None
    for target in targets:
        P = [root.copy(), root + chain["dirs"][0] * lens[0], root + chain["dirs"][0] * lens[0] + chain["dirs"][1] * lens[1], chain["pts"][3].copy()]
        for _ in range(60):
            P[3] = target.copy()
            for i in (2, 1):
                P[i] = P[i + 1] + _u(P[i] - P[i + 1]) * lens[i]; P[i] = _push_out(P[i], C, u, Rt)
            P[0] = root.copy()
            for i in (0, 1, 2):
                P[i + 1] = P[i] + _u(P[i + 1] - P[i]) * lens[i]
                if i < 2: P[i + 1] = _push_out(P[i + 1], C, u, Rt)
            if np.linalg.norm(P[3] - target) < 1e-3: break
        best_P = P; best_tgt = target
        if np.linalg.norm(P[3] - target) < .012: break
    P = best_P; target = best_tgt
    dirs = [_u(P[i + 1] - P[i]) for i in range(3)]
    land = float(np.dot(P[3] - pip, tip - pip) / max(np.dot(tip - pip, tip - pip), 1e-9))
    cross = math.degrees(math.acos(min(1.0, abs(float(np.dot(dirs[2], _u(u)))))))
    outer_tip_ok = np.linalg.norm(_radial(P[3], C, u)) >= np.linalg.norm(_radial(tip, C, u)) - 1e-3 if style != "along" else True
    rep["thumb"] = {"style": style, "landing_frac": round(land, 3), "cross_deg": round(cross, 1), "on_top": bool(outer_tip_ok), "gap_to_target": round(float(np.linalg.norm(P[3] - target)), 4), "estimated": True}
    # the thumb nail faces away from the shaft axis
    dorsal = []
    for i in range(3):
        n_ = _radial((P[i] + P[i + 1]) / 2, C, u); n_ = n_ - dirs[i] * np.dot(n_, dirs[i]); dorsal.append(_u(n_))
    return {"pts": P, "dirs": dirs, "dorsal": dorsal, "radii": list(THUMB_R), "name": "thumb"}


def _push_out(p, C, u, Rt):
    r = _radial(p, C, u); n = np.linalg.norm(r)
    return p + r / n * (Rt - n) if 0 < n < Rt else p


# ----------------------------------------------------------------------------------------------- framing
def frame_standalone(side="r", view="back", roll=0.0, yaw=0.0, pitch=0.0):
    """world frame x right, y up, z toward the viewer. view is the side of the hand the viewer sees; roll spins the hand on the page."""
    I0 = np.array([-1.0 if side == "r" else 1.0, 0, 0]); F0 = np.array([0, 1.0, 0]); B0 = np.array([0, 0, 1.0])
    base = {"back": 0, "palm": 180, "thumb": 90 if side == "r" else -90, "pinky": -90 if side == "r" else 90}.get(view)
    if base is None: raise ValueError(f"unknown view '{view}': back|palm|thumb|pinky")
    M = _Rax(np.array([0, 0, 1.0]), roll) @ _Rax(np.array([1.0, 0, 0]), pitch) @ _Rax(np.array([0, 1.0, 0]), base + yaw)
    return M @ F0, M @ I0, M @ B0


def frame_for_grip(side, u_world, back_world, thumb_sign=1.0, oblique=None):
    """hand frame from a shaft direction and the direction the back of the hand faces (the grip recipe in refstudio.do_grip)"""
    u = _u(u_world) * float(thumb_sign); back = _u(np.asarray(back_world, float)); back = _u(back - u * np.dot(back, u)); ob = math.radians(GRIP_OBLIQUE if oblique is None else float(oblique))
    I = _u(u * math.cos(ob) + _u(np.cross(back, u)) * math.sin(ob) * (-1 if side == "l" else 1))   # so that u * F = +sin(oblique): the shaft runs toward the fingers on the thumb side
    I = _u(I - back * np.dot(I, back))
    F = _u(np.cross(I, back)) if side == "r" else _u(np.cross(back, I))
    return F, I, back


class Cam:
    """orthographic or weak-perspective projection: world (x right, y up, z toward the viewer) to canvas xy (y down) and depth (+ toward the viewer)"""
    def __init__(self, origin, scale=1.0, lens=0.0): self.o = np.asarray(origin, float); self.s = float(scale); self.lens = float(lens)
    def __call__(self, p):
        p = np.asarray(p, float); k = 1.0
        if self.lens:
            k = self.lens / max(self.lens - float(p[2]), .2)
        return (self.o[0] + p[0] * self.s * k, self.o[1] - p[1] * self.s * k), float(p[2]) * self.s


class RigCam:
    """same interface, projecting through a rig camera (world units: hu)"""
    def __init__(self, rig, hu):
        self.rig = rig; self.hu = hu
        import figure as FG; self.FG = FG
    def __call__(self, p):
        xy, z = self.FG._project_mesh(np.asarray(p, float)[None, None], self.rig, self.hu)
        return (float(xy[0, 0, 0]), float(xy[0, 0, 1])), float(z[0, 0]) * self.hu


def _p2(xy): return Point(float(xy[0]), float(xy[1]))


def _hull(*geoms): return unary_union(geoms).convex_hull


def _smooth_form(g, r):
    return g.buffer(r).buffer(-2 * r).buffer(r)


# ----------------------------------------------------------------------------------------------- forms (painter ordering, depth from 3D)
def _world(W, F, I, B, L):
    def wp(q): return W + I * q[0] * L + F * q[1] * L + B * q[2] * L
    return wp


def _capsule(cam, a, b, ra, rb, scale_r=None):
    (pa, za), (pb, zb) = cam(a), cam(b)
    sr = scale_r if scale_r else 1.0
    return _hull(_p2(pa).buffer(ra * sr, 16), _p2(pb).buffer(rb * sr, 16)), (za + zb) / 2


def chain_form(cam, wp, chain, seg_range=None, L=1.0, sr=1.0, shrink=1.0):
    """silhouette and mean depth of a run of phalanges of a chain"""
    pts = chain["pts"]; rad = [q * L * sr * shrink for q in chain["radii"]]; idx = range(len(pts) - 1) if seg_range is None else seg_range
    parts = []; zs = []
    for i in idx:
        (pa, za), (pb, zb) = cam(wp(pts[i])), cam(wp(pts[i + 1]))
        parts.append(_hull(_p2(pa).buffer(rad[i], 16), _p2(pb).buffer(rad[i + 1], 16))); zs.append((za + zb) / 2)
    return unary_union(parts), float(np.mean(zs))


def palm_forms(cam, wp, L, sr, side):
    """palm: ring-lofted mass from wrist to knuckle row, with thenar and hypothenar pads (DATA/hands: palm concave, thumb-base mass)"""
    stations = [(0.00, WRIST_W * .5, PALM_T * 1.0), (.05, WRIST_W * .52, PALM_T * 1.05), (.22, PALM_W * .495, PALM_T * 1.12), (.38, PALM_W * .515, PALM_T * 1.05), (.452, PALM_W * .46, PALM_T * .92), (.482, PALM_W * .28, PALM_T * .5)]
    rings = []
    for f, w, t in stations:
        pts = []
        for a in np.linspace(0, 2 * math.pi, 18, endpoint=False):
            pts.append(wp((math.cos(a) * w, f, math.sin(a) * t)))
        rings.append(pts)
    g = None
    hulls = []
    for i in range(len(rings) - 1):
        pp = [cam(p)[0] for p in rings[i] + rings[i + 1]]; hulls.append(MultiPoint(pp).convex_hull)
    g = unary_union(hulls)
    # thenar pad (thumb base) and hypothenar pad bulge on the palm side and at the outline
    pads = []
    for a, b, r in (((.14, .06, -.03), (.205, .24, -.04), .085), ((-.17, .06, -.02), (-.17, .24, -.03), .070)):
        (p1, _), (p2, _) = cam(wp(a)), cam(wp(b))
        pads.append(_hull(_p2(p1).buffer(r * L * sr, 16), _p2(p2).buffer(r * L * sr * .85, 16)))
    g = _smooth_form(unary_union([g] + pads), L * sr * .022)
    z = float(np.mean([cam(wp((0, f, 0)))[1] for f in (.08, .25, .42)]))
    return g.buffer(0), z


def plan_hand(chains, W, F, I, B, L, cam, side, lod_px=None, shaft=None, sr=1.0, ppu=1.0):
    """chains in local L units, frame in world -> depth-sorted forms and marks. shaft: {C, u, R} in world units for the grip split.
    Each form {name, kind, poly, z, group: back|front, trim}: a list painted in order; `marks` are extra lines drawn after the form below which they sit."""
    wp = _world(W, F, I, B, L)
    L_px = L * ppu * sr; lod = 0 if L_px < HAND_LOD[0] else (1 if L_px < HAND_LOD[1] else 2)
    forms = []; marks = []
    pal, palz = palm_forms(cam, wp, L, sr, side)
    bumps = [_p2(cam(wp(chains[fn]["pts"][0] + np.array([0, 0, .025])))[0]).buffer(chains[fn]["radii"][0] * L * sr * .72, 16) for fn in FINGERS if float(np.dot(chains[fn]["dirs"][0], [0, 0, -1.0])) > .35]
    if bumps: pal = _smooth_form(unary_union([pal] + bumps), L * sr * .02)

    # shaft plane for the front/behind split
    def in_front(zval, a3, b3):
        if shaft is None: return True
        mid = (np.asarray(a3) + np.asarray(b3)) / 2
        C3, u3, Rw = shaft["C"], shaft["u"], shaft["R"]; zc = cam(C3 + u3 * float(np.dot(mid - C3, u3)))[1]
        return zval >= zc

    if lod == 0:   # one mass: fingers grouped with the palm
        parts = [pal]
        for fn in FINGERS:
            g, _ = chain_form(cam, wp, chains[fn], None, L, sr); parts.append(g)
        g2, _ = chain_form(cam, wp, chains["thumb"], None, L, sr)
        m = unary_union(parts).buffer(L * sr * .03).buffer(-L * sr * .03)
        forms = [{"name": "hand", "kind": "palm", "poly": m, "z": palz, "group": "front", "trim": None, "fingers": 0}, {"name": "thumb", "kind": "thumb", "poly": g2, "z": palz + 1, "group": "front", "trim": m}]
        return {"forms": forms, "marks": [], "lod": 0, "L_px": L_px, "palm": pal}

    # palm and finger bases (finger bases merge into the palm: no line across the knuckle row where the finger continues the form, DATA/hands block_then_outline)
    behind = []; front = []
    palm_front = shaft is None or palz >= cam(shaft["C"])[1]
    (behind if not palm_front else front).append({"name": "palm", "kind": "palm", "poly": pal, "z": palz, "group": "front" if palm_front else "back", "trim": None})

    def add_chain(chain, name, kind):
        if shaft is None:
            g, z = chain_form(cam, wp, chain, None, L, sr)
            base_z = cam(wp(chain["pts"][1]))[1]
            is_behind = not (z >= palz - L * sr * .22 or base_z >= palz - L * sr * .12)
            (behind if is_behind else front).append({"name": name, "kind": kind, "poly": g, "z": (z if is_behind else max(z, palz + 1e-3)), "group": "back" if is_behind else "front", "trim": pal, "chain": chain, "seg": list(range(len(chain["pts"]) - 1)), "base": True})
            return
        # split the chain into runs on one side of the shaft
        pts = chain["pts"]; n = len(pts) - 1; sides = []
        for i in range(n):
            a3, b3 = wp(pts[i]), wp(pts[i + 1]); z = (cam(a3)[1] + cam(b3)[1]) / 2; sides.append(in_front(z, a3, b3))
        i = 0
        while i < n:
            j = i
            while j + 1 < n and sides[j + 1] == sides[i]: j += 1
            g, z = chain_form(cam, wp, chain, range(i, j + 1), L, sr)
            target = front if sides[i] else behind
            tr = pal if (i == 0 and kind == "finger") else (pal if kind == "thumb" and i == 0 else None)
            target.append({"name": f"{name}_{i}", "kind": kind, "poly": g, "z": z, "group": "front" if sides[i] else "back", "trim": tr, "chain": chain, "seg": list(range(i, j + 1)), "first": i == 0})
            i = j + 1

    def cam_scale(): return getattr(cam, "s", getattr(cam, "hu", 1.0))

    for fn in FINGERS: add_chain(chains[fn], fn, "finger")
    add_chain(chains["thumb"], "thumb", "thumb")

    # sort each group far to near; ties favour palm below fingers (palm first in open back views: fingers draw over the palm and their bases trim into it)
    for grp in (behind, front):
        for f in grp: f["key"] = f["z"] + (.0001 if f["kind"] != "palm" else 0.0)
        grp.sort(key=lambda f: f["key"])
        for f in grp: f.pop("key", None)
    forms = behind + front

    if lod == 2:
        _marks(chains, wp, cam, L, sr, side, forms, marks, B, F, I)
    return {"forms": forms, "marks": marks, "lod": lod, "L_px": L_px, "palm": pal}


def _facing(n_world, cam):
    """how much a world normal faces the viewer"""
    a, _ = cam((0, 0, 0)); b, zb = cam(np.asarray(n_world) * 1000)
    return float(np.sign(zb)) * (1.0 / (1.0 + math.hypot(b[0] - a[0], b[1] - a[1]) / max(abs(zb), 1e-6)))


def _marks(chains, wp, cam, L, sr, side, forms, marks, B, F, I):
    """nails where the nail plate faces the viewer; knuckle arcs on the back; joint creases where the finger folds. Thin and short: no ruled grids."""
    def world_vec(v): return I * v[0] + F * v[1] + B * v[2]
    ax = _cam_axis(cam); L_px_hi = L * sr >= 180.0   # estimated: DIP creases only on big hands
    for fn in FINGERS + ("thumb",):
        c = chains[fn]; pts = c["pts"]; rr = c["radii"]; n = len(pts) - 1
        d = c["dirs"][n - 1]; dors = c["dorsal"][n - 1]; dw = world_vec(d); nm = _u(world_vec(dors)); wd = _u(np.cross(nm, dw))
        ntip, nbase = pts[n], pts[n - 1]; rt = rr[n]; w = rt * (.78 if fn != "thumb" else .86); ln = float(np.linalg.norm(ntip - nbase)) * .62
        # nail (a U on the back of the last phalanx, base toward the joint), only where its plate faces the viewer
        if float(np.dot(nm, ax)) > .35:
            ctr = nbase + (ntip - nbase) * .55
            outline = []
            for ang in np.linspace(0, 2 * math.pi, 26, endpoint=False):
                ca, sa = math.cos(ang), math.sin(ang)
                ex = math.copysign(abs(ca) ** .62, ca) * w; ey = math.copysign(abs(sa) ** .85, sa) * ln / 2
                t_ = max(0.0, 1 - (ex / max(w, 1e-6)) ** 2)
                pos = wp(ctr + dors * rr[n] * (.72 + .22 * math.sqrt(t_))) + wd * ex * L + dw * ey * L
                outline.append(cam(pos)[0])
            poly = Polygon(outline).buffer(0)
            if poly.geom_type == "Polygon" and poly.area > 1e-3: marks.append({"type": "nail", "of": fn, "seg": n - 1, "poly": poly, "name": f"{fn}_nail"})
        joints = (("mcp", 0), ("pip", 1), ("dip", 2)) if fn != "thumb" else (("mcp", 1), ("ip", 2))
        for lbl, j in joints:
            if j >= n: continue
            jc = pts[j]; dm = c["dirs"][min(j, n - 1)]; dorm = c["dorsal"][min(j, n - 1)]
            wd_j = _u(np.cross(world_vec(dorm), world_vec(dm))); fc = float(np.dot(_u(world_vec(dorm)), ax))
            rj = rr[j]
            if fc > .3:
                if lbl == "mcp" and fn != "thumb":   # knuckle: a small arc over the MCP head, the row arched toward the middle (DATA/hands rules)
                    _arc(marks, cam, wp, jc, _u(world_vec(dorm)), wd_j, rj * L * .7, rj * L * 1.02, fn, "knuckle", f"{fn}_{lbl}", owner="palm")
                elif lbl in ("pip", "ip") or (lbl == "dip" and L_px_hi):
                    _arc(marks, cam, wp, jc, _u(world_vec(dorm)), wd_j, rj * L * (.55 if lbl != "dip" else .42), rj * L * .95, fn, "crease", f"{fn}_{lbl}", seg=j)
            elif fc < -.3 and (lbl in ("pip", "ip") or (lbl == "dip" and L_px_hi)):   # palm side: one joint crease, shorter
                _arc(marks, cam, wp, jc, -_u(world_vec(dorm)), wd_j, rj * L * .55, rj * L * .9, fn, "crease_palm", f"{fn}_{lbl}", seg=j)
    if -float(np.dot(_u(B), ax)) > .5:
        def curve(q): return [cam(wp(np.array([a, b, -PALM_T * .85])))[0] for a, b in q]
        for q in ([(.205, .305), (.145, .27), (.11, .18), (.105, .09), (.12, .025)],      # life line around the thenar pad (positions estimated, DATA/hands rules)
                  [(.21, .355), (.09, .345), (-.05, .325), (-.17, .29)],                  # head line
                  [(.21, .405), (.06, .405), (-.08, .395), (-.19, .36)]):                 # heart line
            pts_ = curve(q); marks.append({"type": "palm_crease", "of": "palm", "pts": pts_, "name": "palm", "owner": "palm"})


def _cam_axis(cam):
    return np.array([0, 0, 1.0]) if not hasattr(cam, "rig") else _u(np.linalg.inv(_rx_cam(cam.rig)) @ np.array([0, 0, 1.0]))


def _rx_cam(rig):
    import figure as FG
    return FG._Rx(rig["camera"]["pitch"])


def _arc(marks, cam, wp, center_l, up_w, width_w, half_w, r, of, kind, name, seg=None, owner=None):
    cw = wp(center_l); pts = []
    for t in np.linspace(-1, 1, 9):
        offs = up_w * math.sqrt(max(1e-4, 1 - t * t * .75)) * r + width_w * t * half_w
        pts.append(cam(cw + offs)[0])
    marks.append({"type": kind, "of": of, "pts": pts, "name": name, "seg": seg, "owner": owner})


# ----------------------------------------------------------------------------------------------- feet
# Foot skeleton (units F = heel to toe tip; t along, lat toward the big toe side, up): spheres joined by hulls, so the same construction reads from every angle.
# Side barefoot DATA/characters (n=20): ankle .15/.26, ball .76, instep peak .51/.19; sole widths DATA/hands (ball .38, waist .26, heel .235 of F); malleolus inner above outer (hand.json .06, manga_big p148, Goldman).
# Radii and joint heights are estimated from those landmarks. Arch: inner side lifted .12 at .45 (hand.json/foot.json): it shows as an interior line on the inner side, the outer edge stays on the ground.
FOOT_SPH = {"ank_top": (.15, 0.0, .36, .100), "ank": (.15, 0.0, .26, .112), "heel_top": (.105, 0.0, .17, .088), "heel": (.075, 0.0, .075, .075),
            "instep": (.40, 0.0, .158, .080), "mid_in": (.42, .10, .10, .060), "mid_out": (.42, -.085, .052, .055), "ball_in": (.74, .118, .055, .055), "ball_out": (.70, -.105, .042, .046)}
FOOT_EDGES = [("ank_top", "ank"), ("ank", "heel_top"), ("heel_top", "heel"), ("ank", "instep"), ("heel_top", "instep"), ("heel", "mid_out"), ("heel", "mid_in"), ("instep", "mid_in"), ("instep", "mid_out"),
              ("mid_in", "ball_in"), ("mid_out", "ball_out"), ("instep", "ball_in"), ("instep", "ball_out"), ("ball_in", "ball_out")]
TOES = [{"lat": .125, "base": (.74, .048), "tip": (1.00, .036, .040)}, {"lat": .052, "base": (.76, .038), "tip": (.975, .027, .032)}, {"lat": -.012, "base": (.755, .036), "tip": (.95, .025, .030)},
        {"lat": -.07, "base": (.74, .033), "tip": (.925, .023, .027)}, {"lat": -.122, "base": (.72, .03), "tip": (.895, .021, .024)}]   # t, radius along the row; big toe medial and longest, tips step back on an arc (DATA/hands feet; estimated)


def _hull2(cam, a, b, ra, rb):
    (pa, za), (pb, zb) = cam(a), cam(b)
    return _hull(_p2(pa).buffer(ra, 16), _p2(pb).buffer(rb, 16)), (za + zb) / 2


def plan_foot(ankle_w, A, Lat, U, F_len, cam, side, shoe=None, ppu=1.0, heel=0.0, sr=1.0, leg=True):
    """A: heel->toe unit (world), Lat: toward the big toe side, U: up. The ankle world position is the ankle joint (t .15, up .26 in foot units).
    shoe: None | {"type": "shoe|boot|sandal", "height": .9}. Returns depth-sorted forms, marks, and the ground points in canvas coords."""
    F = F_len; sc = F * sr
    def fp(t, lat, up): return ankle_w + A * ((t - .15) * F) + Lat * (lat * F) + U * ((up - .26) * F)
    ax = _cam_axis(cam); side_view = abs(float(np.dot(_u(Lat), ax))) > .72; forms = []; marks = []
    kind = (shoe or {}).get("type")
    E = tpl("foot")["shoe"]["envelope"]; off_side, off_toe, off_sole = E["side"], E["toe"], E["sole"]   # shoe envelope (A71-78 etc., foot.json)
    def body(extra=0.0, drop_top=False):
        cs = {k: v for k, v in FOOT_SPH.items() if not (drop_top and k == "ank_top")}; parts = []; zs = []
        for a, b in FOOT_EDGES:
            if a not in cs or b not in cs: continue
            pa = fp(*cs[a][:3]); pb = fp(*cs[b][:3])
            g, z = _hull2(cam, pa, pb, (cs[a][3] + extra) * sc, (cs[b][3] + extra) * sc); parts.append(g); zs.append(z)
        return unary_union(parts), float(np.mean(zs))
    bare = shoe is None or kind == "sandal"
    # ground: lowest silhouette point (canvas y down), computed once from the construction spheres; a shoe's sole adds its thickness
    ground_pts = [fp(FOOT_SPH[k][0], FOOT_SPH[k][1], 0.0) for k in ("heel", "ball_in", "ball_out", "mid_out")]
    ground_y = max(cam(p)[0][1] for p in ground_pts)
    if bare:
        g, z = body()
        if leg:
            stub = _hull2(cam, fp(.15, 0, .26), ankle_w + U * F * .62, .118 * sc, .135 * sc)[0]
            g = unary_union([g, stub])
        foot = _smooth_form(g.buffer(0), sc * .012)
        forms.append({"name": "foot", "kind": "foot", "poly": foot, "z": z})
        # toes: individual capsules on the row; from the side, the far toes are one mass behind the near toe (no stack of parallel arcs)
        toes = []
        for k, T in enumerate(TOES):
            p0 = fp(T["base"][0], T["lat"] * .95, .058); p1 = fp((T["base"][0] + T["tip"][0]) / 2, T["lat"], .055); p2 = fp(T["tip"][0], T["lat"] * 1.02, .05)
            a1, z1 = _hull2(cam, p0, p1, T["base"][1] * sc, (T["base"][1] + T["tip"][1]) * .5 * sc)
            a2, z2 = _hull2(cam, p1, p2, (T["base"][1] + T["tip"][1]) * .5 * sc, T["tip"][1] * sc)
            toes.append((k, unary_union([a1, a2]), (z1 + z2) / 2, p2, T))
        toes.sort(key=lambda q: q[2])
        if side_view:
            near = toes[-1]; far = unary_union([q[1] for q in toes[:-1]])
            forms.append({"name": "toes_far", "kind": "toe", "poly": far, "z": z - 1e-4, "trim": foot})
            forms.append({"name": f"toe{near[0]}", "kind": "toe", "poly": near[1], "z": z + 1e-3, "trim": foot})
        else:
            for k, g_t, zt, tip3, T in toes: forms.append({"name": f"toe{k}", "kind": "toe", "poly": g_t, "z": z + 1e-3 + 1e-4 * k, "trim": foot})
    if shoe:
        H = float(shoe.get("heel", heel)) * F; sole_th = off_sole * sc
        # sole: heel to toe footprint between up=0 and up=-off_sole; a plate that sits flat on the ground (the heel block carries the rest)
        foot_pr = [(0, .0), (.04, .07), (.2, .115), (.42, .1), (.74, .165), (.92, .13), (1.05, .05), (1.08, 0), (1.05, -.05), (.92, -.12), (.74, -.15), (.42, -.1), (.2, -.105), (.04, -.07)]
        rim_top = [cam(fp(t, lat, 0.0))[0] for t, lat in foot_pr]; rim_bot = [cam(fp(t, lat, -off_sole))[0] for t, lat in foot_pr]
        sole = MultiPoint(rim_top + rim_bot).convex_hull
        if H > 1e-6:   # heel block under the heel (estimated: blends into the sole; heel_pitch from foot.json asin(h/(.7F)) raises the seat)
            bl = [cam(fp(t, lat, -off_sole - H / F))[0] for t, lat in foot_pr[:6]]
            sole = unary_union([sole, MultiPoint([cam(fp(t, lat, 0.0))[0] for t, lat in foot_pr[:6]] + bl).convex_hull]).buffer(0)
        ground_y = max(ground_y, max(y for x, y in sole.exterior.coords))
        forms.append({"name": "sole", "kind": "sole", "poly": sole, "z": float(np.mean([cam(fp(.5, 0, 0))[1]])) - .05 * sc})
        if kind in ("shoe", "boot"):
            g, z = body(extra=off_side * .9, drop_top=True)
            cap = _hull2(cam, fp(.76, .02, .07), fp(1.0 + off_toe * .35, .015, .05), .125 * sc, .075 * sc)[0]
            parts = [g, cap]
            if kind == "boot":
                top_h = float(shoe.get("height", .9))
                sr_ = float(shoe.get("shaft_r", .142)); parts.append(_hull2(cam, fp(.16, 0, .3), ankle_w + U * F * top_h, sr_ * sc, sr_ * .95 * sc)[0])   # shaft_r: fit it to the leg when known
            upper = _smooth_form(unary_union(parts).buffer(0), sc * .035)
            forms.append({"name": "upper", "kind": "shoe", "poly": upper, "z": z})
            # collar opening: a rim at the top of the upper (a shoe's foot opening reads the volume from any view, not a sticker)
            rim_h = .36 if kind == "shoe" else float(shoe.get("height", .9))
            ctr = fp(.14, 0, rim_h) if kind == "shoe" else ankle_w + U * F * rim_h
            ell = []
            for ang in np.linspace(0, 2 * math.pi, 28):
                q = ctr + (A * .1 * math.cos(ang) + Lat * .115 * math.sin(ang)) * F
                ell.append(cam(q)[0])
            if float(np.dot(_u(U), ax)) > .1: marks.append({"type": "collar", "of": "upper", "pts": ell, "owner": "upper"})
            # a vamp seam across the instep
            if not side_view:
                seam = [cam(fp(.6, lat, .12 + .05 * (1 - (lat / .16) ** 2)))[0] for lat in np.linspace(-.16, .16, 11)]
                marks.append({"type": "seam", "of": "upper", "pts": seam, "owner": "upper"})
        if kind == "sandal":   # straps across the instep and ankle over the bare foot
            for (t0, up0, w0) in ((.62, .1, .16), (.26, .24, .12)):
                strap = [cam(fp(t0 + t0 * .0, lat, up0 + .02 * (1 - (lat / w0) ** 2)))[0] for lat in np.linspace(-w0, w0, 11)]
                marks.append({"type": "strap", "of": "foot", "pts": strap, "owner": "foot"})
    if bare and not side_view is None:
        ax2 = ax; d_u = float(np.dot(_u(U), ax2))
        if d_u > .35:   # toenails from above
            for k, T in enumerate(TOES):
                c3 = fp(T["tip"][0] - .018, T["lat"] * 1.02, .05 + T["tip"][1] * .8); c2, _ = cam(c3)
                r = T["tip"][1] * sc * .62
                marks.append({"type": "nail", "of": f"toe{k}", "poly": Point(c2).buffer(r, 8), "owner": f"toe{k}"})
        for lat_sign, up in ((1, .26 + tpl("foot")["malleolus"]["inner_above_outer"]), (-1, .26)):
            n_ = _u(Lat) * lat_sign; f_ = float(np.dot(n_, ax2))
            if f_ > .55:   # malleolus bump: the inner one higher (manga_big p148, Goldman); drawn on the side facing the viewer
                c3 = fp(.15, lat_sign * .124, up); c2, _ = cam(c3)
                r = .052 * sc
                arc = [(c2[0] + math.cos(a) * r, c2[1] + math.sin(a) * r * 1.08) for a in np.linspace(math.radians(25), math.radians(205), 13)]
                marks.append({"type": "malleolus", "of": "foot", "pts": arc, "owner": "foot"})
        # the arch shows as an interior line from the inner side (estimated curve along the raised inner edge, foot.json arch lift .12 at .45)
        inner = float(np.dot(_u(Lat), ax2))
        if inner > .55:
            arch = [cam(fp(t, .14, .025 + .12 * max(0.0, 1 - abs(t - .45) / .3)))[0] for t in np.linspace(.18, .72, 11)]
            marks.append({"type": "arch", "of": "foot", "pts": arch, "owner": "foot"})
    return {"forms": forms, "marks": marks, "ground_y": float(ground_y), "ball": cam(fp(.74, 0, 0))[0], "heel": cam(fp(.08, 0, 0))[0]}


# ----------------------------------------------------------------------------------------------- close-up measures (read by checks/contact.py)
def grip_metrics(chains, rep, F, I, B, W, L):
    """world-space measures of a closed grip for checks/contact.py: tip-to-shaft gaps, joint penetration, finger order along the shaft, PIP row angle, thumb placement"""
    u_l = np.asarray(rep["shaft"]["u"]); C_l = np.asarray(rep["shaft"]["C"]); R = float(rep["shaft"]["R"]); out = {}
    for fn in FINGERS:
        c = chains[fn]; pts = c["pts"]; rr = c["radii"]
        pen = max(0.0, max((R + rr[j] * .5) - float(np.linalg.norm(_radial(pts[j], C_l, u_l))) for j in range(1, 4)))
        gap = float(np.linalg.norm(_radial(pts[3], C_l, u_l))) - (R + rr[3] * .8)
        out[fn] = {"penetration": round(pen, 4), "tip_gap": round(gap, 4), "pip": [round(float(x), 4) for x in pts[1]]}
    stations = [float(np.dot(chains[f]["pts"][1] - C_l, u_l)) for f in FINGERS]
    out["order_along_shaft"] = [round(s, 4) for s in stations]
    out["pip_row_deg"] = rep.get("pip_row_deg")
    out["thumb"] = rep.get("thumb")
    return out


__all__ = ["solve_grip", "plan_hand", "plan_foot", "hand_rest", "frame_standalone", "frame_for_grip", "Cam", "RigCam", "grip_metrics"]
