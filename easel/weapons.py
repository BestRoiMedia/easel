"""Weapons, props, grips and armour (own code; rules paraphrased in _research/How-to-draw-books/NOTES_costumes_weapons.md).

weapon     parts in order on ONE axis (pommel / grip / guard / blade|head|shaft|cap...), a visible band at every part
           boundary, blade bevel line + fuller, materials as presets (steel two-plane bevel + continuous edge line +
           long streaks, blackened iron, brass, wood haft with long grain, leather/cord wrap as a helix/lattice).
grip_hand  a hand around a handle in TWO layers: back of the hand/palm behind the handle, the wrapping fingers and
           thumb in front, so the prop passes THROUGH the hand (never pasted on top).
armor_plate overlapping lames on cross-section arcs, rolled edges and rivets.
checks     grip_fit (GRIP_DIAMETER, GRIP_LENGTH, GRIP_SEAT), GRIP_THROUGH, PROP_READ, PROP_MIN_WIDTH, EDGE_HIGHLIGHT_READ,
           PROP_MERGE; thresholds calibrated on our fixtures (selftest), the book numbers were starting points.
"""
import math
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from core import pen, BadOp

MATERIALS = {
    "steel":        {"base": "steel", "planes": True, "edge_line": "steel.highlight", "streaks": 2, "dark_flat": "steel.deep"},
    "blackened":    {"base": "iron", "planes": True, "edge_line": "iron.light", "streaks": 2, "dark_flat": "iron.deep"},
    "brass":        {"base": "brass", "planes": False, "spec": "soft", "streaks": 1},
    "wood_haft":    {"base": "wood", "grain": True},
    "lacquer":      {"base": "lacquer", "planes": False, "streaks": 2, "spec": "hard"},
    "leather_wrap": {"base": "leather", "wrap": "spiral"},
    "cord_wrap":    {"base": "cord", "wrap": "lattice"},
}


def _frame(axis):
    a, b = np.asarray(axis[0], float), np.asarray(axis[1], float); L = float(np.hypot(*(b - a)))
    u = (b - a) / (L or 1); n = np.array([-u[1], u[0]])
    return a, u, n, L


def _station_poly(a, u, n, s0, s1, w0, w1, profile=None, k=16):
    """outline of a part between arc stations s0..s1 with half-widths w0 -> w1 (or a profile [(t, hw)...])"""
    t = np.linspace(0, 1, k)
    hw = np.interp(t, [p[0] for p in profile], [p[1] for p in profile]) if profile else w0 + (w1 - w0) * t
    S = s0 + (s1 - s0) * t
    left = a[None] + u[None] * S[:, None] + n[None] * hw[:, None]; right = a[None] + u[None] * S[:, None] - n[None] * hw[:, None]
    return Polygon(np.vstack([left, right[::-1]])).buffer(0)


def build(spec):
    """-> dict(parts=[{name, kind, geom, s0, s1, hw, material}], bands=[geom], lines={kind: [pts...]}, axis frame)"""
    a, u, n, L = _frame(spec["axis"]); parts = []; s = 0.0; out_lines = {"bevel": [], "fuller": [], "edge": []}
    total = sum(float(p["len"]) for p in spec["parts"])
    for p in spec["parts"]:
        ln = float(p["len"]) / total * L; s0, s1 = s, s + ln; s = s1
        kind = p["part"]; w = p.get("width", 0.05)
        ws = [x * L for x in (w if isinstance(w, (list, tuple)) else [w, w])]
        if kind == "blade":
            prof = p.get("profile", "straight"); base, mid, tip = (ws + [0.0, 0.0])[:3] if len(ws) >= 3 else (ws[0], ws[-1], 0.0)
            pr = {"straight": [(0, base), (0.75, mid), (1, tip)], "sabre": [(0, base), (0.6, mid * 1.08), (1, tip)],
                  "leaf": [(0, base * 0.8), (0.55, mid * 1.35), (1, tip)], "cleaver": [(0, base), (0.85, mid * 1.4), (1, mid * 1.2)]}.get(prof)
            g = _station_poly(a, u, n, s0, s1, 0, 0, pr)
            # bevel line: inner offset parallel to the cutting edge (one side for single-edged)
            t = np.linspace(0, 1, 16); hw = np.interp(t, [q[0] for q in pr], [q[1] for q in pr]); S = s0 + (s1 - s0) * t
            bev = p.get("bevel", 0.3)
            sides = (1, -1) if p.get("edge", "double") == "double" else (-1,)
            for sd in sides:
                out_lines["bevel"].append((a[None] + u[None] * S[:, None] + n[None] * (sd * hw * (1 - bev))[:, None])[:-2].tolist())
                out_lines["edge"].append((a[None] + u[None] * S[:, None] + n[None] * (sd * hw * 0.92)[:, None]).tolist())
            if p.get("fuller"):
                f0, f1 = p["fuller"].get("from", 0.08), p["fuller"].get("to", 0.6)
                out_lines["fuller"].append([(a + u * (s0 + (s1 - s0) * f0)).tolist(), (a + u * (s0 + (s1 - s0) * f1)).tolist()])
        elif kind in ("pommel", "cap", "ferrule") and p.get("shape") == "ring":   # a hanging loop
            r = ws[0]; c = a + u * (s0 + s1) / 2
            g = Point(c).buffer(r * 1.25).difference(Point(c).buffer(r * 0.62))
        elif kind in ("pommel", "cap", "ferrule"):
            r = ws[0]; c = a + u * (s0 + s1) / 2
            g = unary_union([_station_poly(a, u, n, s0, s1, r, r * p.get("taper", 0.85)), Point(c).buffer(r * 0.9)]) if p.get("shape") == "disc" else \
                _station_poly(a, u, n, s0, s1, r, r * p.get("taper", 0.85))
        elif kind == "guard":
            span = p.get("span", 0.2) * L / 2; th = (s1 - s0)
            shape = p.get("shape", "bar")
            if shape == "disc": g = Point(a + u * (s0 + s1) / 2).buffer(span)
            elif shape == "crescent":
                c = a + u * (s0 + s1) / 2
                g = Polygon([tuple(c - n * span - u * th), tuple(c - n * span * 0.6 + u * th), tuple(c + u * th * 0.4), tuple(c + n * span * 0.6 + u * th), tuple(c + n * span - u * th), tuple(c - u * th * 0.2)]).buffer(0)
            else: g = _station_poly(a, u, n, s0, s1, span, span * 0.95)
        elif kind == "head":   # hook / spike / axe head on a haft
            hk = p.get("shape", "spike"); r = ws[0]
            if hk == "hook":   # a spike tip plus a side hook that curves BACK toward the handle
                ln_ = s1 - s0; base_ = a + u * (s0 + ln_ * 0.55)
                hook = pen.tube([tuple(base_), tuple(base_ + u * ln_ * 0.18 + n * r * 2.6), tuple(base_ + n * r * 4.4 - u * ln_ * 0.05),
                                 tuple(base_ + n * r * 4.6 - u * ln_ * 0.42)], [r * 1.7, r * 1.4, r * 1.0, r * 0.35], round=0.6)[0]
                g = unary_union([_station_poly(a, u, n, s0, s1, r, r * 0.12), hook])
            else: g = _station_poly(a, u, n, s0, s1, r, 0.0)
        else:   # grip / shaft / haft / collar
            g = _station_poly(a, u, n, s0, s1, ws[0], ws[-1])
        parts.append({"name": p.get("id", kind), "kind": kind, "geom": g, "s0": s0, "s1": s1, "hw": max(ws), "material": p.get("material"),
                      "wrap": p.get("wrap"), "spec": p})
    bands = []
    for p0, p1 in zip(parts[:-1], parts[1:]):   # a visible band at every part boundary (reads as several shapes on one axis)
        if p0["spec"].get("band") is False or p1["kind"] == "blade" and p0["kind"] == "guard": continue
        hw = max(p0["hw"], p1["hw"]) * 1.12; s0 = p0["s1"]
        bands.append(_station_poly(a, u, n, s0 - hw * 0.35, s0 + hw * 0.35, hw, hw))
    return {"parts": parts, "bands": bands, "lines": out_lines, "frame": (a.tolist(), u.tolist(), n.tolist(), L)}


def wrap_lines(part, frame, pattern="spiral", pitch=None, seed=0):
    """helix (spiral) or crossing lattice bands across a grip cylinder, front half only"""
    a, u, n, L = (np.asarray(frame[0]), np.asarray(frame[1]), np.asarray(frame[2]), frame[3])
    r = part["hw"]; pitch = pitch or r * 2.2; out = []
    dirs = (1,) if pattern == "spiral" else (1, -1)
    for d in dirs:
        s = part["s0"]
        while s < part["s1"] - 1e-6:
            t = np.linspace(0, 1, 10); ss = s + t * pitch * 0.5; ok = ss <= part["s1"]
            pts = a[None] + u[None] * ss[:, None] + n[None] * (d * r * np.cos(np.pi * t))[:, None]
            if ok.sum() > 2: out.append(pts[ok].tolist())
            s += pitch * 0.5
    return out


def shade_material(pp, frame, light, palette_ref, mat, rng):
    """[(geom, colour ref, opacity)] for a part: two-plane hard shading (steel), long streaks, edge line, grain"""
    a, u, n, L = (np.asarray(frame[0]), np.asarray(frame[1]), np.asarray(frame[2]), frame[3])
    g = pp["geom"]; out = []; M = MATERIALS.get(mat or "", {}); base = palette_ref
    lit_side = 1 if float(np.dot(n, light)) > 0 else -1
    if M.get("planes"):   # bevel planes: the half facing away from the light is one hard shadow plane
        half = Polygon([tuple(a - u * L), tuple(a + u * 2 * L), tuple(a + u * 2 * L - n * lit_side * L), tuple(a - u * L - n * lit_side * L)])
        out.append((g.intersection(half), f"{base}.shadow", 1.0))
        out.append((g.intersection(half).intersection(g.buffer(-pp["hw"] * 0.35)), f"{base}.deep", 0.9))
    else:   # round section: a hard core shadow band on the far side, a reflected sliver at the very edge
        S = np.linspace(pp["s0"], pp["s1"], 12)
        band = Polygon(np.vstack([a[None] + u[None] * S[:, None] - n[None] * lit_side * pp["hw"] * 0.15,
                                  (a[None] + u[None] * S[:, None] - n[None] * lit_side * pp["hw"] * 1.3)[::-1]]))
        out.append((g.intersection(band), f"{base}.shadow", 1.0))
        out.append((g.intersection(band).difference(g.buffer(-pp["hw"] * 0.18)), f"{base}.light", 0.55))
    for k in range(M.get("streaks", 0)):   # long reflection streaks parallel to the axis
        off = lit_side * pp["hw"] * (0.35 + 0.25 * k); s0 = pp["s0"] + (pp["s1"] - pp["s0"]) * (0.1 + 0.08 * k); s1 = pp["s1"] - (pp["s1"] - pp["s0"]) * (0.15 + 0.1 * k)
        st = LineString([tuple(a + u * s0 + n * off), tuple(a + u * s1 + n * off)]).buffer(pp["hw"] * (0.12 - 0.04 * k), cap_style=1)
        out.append((st.intersection(g.buffer(-0.3)), f"{base}.highlight", 0.9))
    if M.get("grain"):
        for k in range(3):
            off = (k - 1) * pp["hw"] * 0.5 + rng.uniform(-0.1, 0.1) * pp["hw"]
            S = np.linspace(pp["s0"], pp["s1"], 14)
            pts = a[None] + u[None] * S[:, None] + n[None] * (off + np.sin(S / (pp["hw"] * 6 + 1e-6) + k) * pp["hw"] * 0.12)[:, None]
            out.append((LineString(pts).buffer(max(0.25, pp["hw"] * 0.07)).intersection(g.buffer(-0.4)), f"{base}.deep", 0.6))
    return out


HAND = {"palm_w_L": 0.42, "finger_w_L": [0.125, 0.13, 0.12, 0.105], "knuckle_drop_L": [0.0, 0.03, 0.06, 0.1],
        "source": "estimated (grips n=11, DATA/weapons/grips.json)", "cite": "TEMPLATES/bodies.md hand: palm 0.447 L (n=6), fingers of middle index .852 ring .907 little .609 (n=6), little width x0.85, knuckle arc"}


def grip_hand(c, axis_dir, hu, side=1, scale=1.0, curl_dir=1, L=None, detail=False):
    """(legacy two-layer paddle, kept byte-stable for replay and golden; new drawings: `hand` op or grip_hand3d) hand around a handle at point c (handle direction axis_dir): (back geometry, front fingers geometry, thumb[, lines]).
    L = hand length (measured template): palm width and finger widths come from it; with detail=True also returns the
    finger separation lines and the PIP / DIP creases so the segments read."""
    u = np.asarray(axis_dir, float); u /= np.hypot(*u); n = np.array([-u[1], u[0]]) * side
    c = np.asarray(c, float); L = L or 0.7 * hu * scale
    w = HAND["palm_w_L"] * L * 1.1; d = 0.3 * L      # band of the four fingers along the handle, knuckle depth
    back = Polygon([tuple(c - u * w * 0.55 + n * d * 0.4), tuple(c + u * w * 0.55 + n * d * 0.4), tuple(c + u * w * 0.5 + n * d * 1.6),
                    tuple(c - u * w * 0.45 + n * d * 1.7)]).buffer(d * 0.35)
    fingers, lines = [], []
    widths = [f * L for f in HAND["finger_w_L"]]; tot = sum(widths); o = -tot / 2
    for k, t in enumerate(widths):   # index .. little: the knuckles step down the arc, the little finger narrower
        mid = o + t / 2; drop = HAND["knuckle_drop_L"][k] * L
        top, bot = d * 0.9 - drop, -d * (1.05 - 0.06 * k)
        fingers.append(Polygon([tuple(c + u * (mid - t * 0.48) + n * top), tuple(c + u * (mid + t * 0.48) + n * top),
                                tuple(c + u * (mid + t * 0.44) + n * bot), tuple(c + u * (mid - t * 0.44) + n * bot)]).buffer(t * 0.12))
        if detail:
            for f_ in (0.18, -0.55):   # PIP crease where the finger turns over the handle, DIP crease near the tip
                y_ = top + (bot - top) * (0.45 if f_ > 0 else 0.82)
                lines.append([tuple(c + u * (mid - t * 0.3) + n * (y_ + 0.03 * L)), tuple(c + u * mid + n * y_), tuple(c + u * (mid + t * 0.3) + n * (y_ + 0.03 * L))])
            if k < 3: lines.append([tuple(c + u * (o + t) + n * (top - 0.04 * L)), tuple(c + u * (o + t) + n * (bot + 0.05 * L))])   # separation
        o += t
    thumb = pen.tube([tuple(c + u * w * 0.55 + n * d * 1.2), tuple(c + u * w * 0.62 - n * d * 0.2), tuple(c + u * w * 0.25 - n * d * 0.75)],
                     [0.24 * L, 0.21 * L, 0.17 * L], round=0.5)[0]
    if detail:
        lines.append([tuple(c + u * w * 0.36 - n * d * 0.5), tuple(c + u * w * 0.3 - n * d * 0.72)])   # thumb tip joint
        return back, unary_union(fingers), thumb, lines
    return back, unary_union(fingers), thumb


def grip_hand3d(c, axis_dir, L, side="r", back=(0, 0, -1), radius=.1, shaft=False):
    """the same contract as grip_hand (back, fingers/front, thumb, lines) from the 3D hand in hands.py: real curled fingers and depth order instead of the two-layer paddle.
    c canvas point on the handle, axis_dir canvas direction (x right, y down), L hand length in canvas units. Used by hands that want the geometry without an op; the `hand` op is the normal route."""
    import hands as H
    d = np.asarray(axis_dir, float); d = d / np.hypot(*d)
    Wl = np.zeros(3); cam = H.Cam(c, 1.0); back = H._u(np.asarray(back, float)); u3 = np.array([d[0], -d[1], 0.0])
    F, I, B = H.frame_for_grip(side, u3, back)
    chains, rep = H.solve_grip(radius)
    Cw = H._world(Wl, F, I, B, L)(np.asarray(rep["shaft"]["C"])); W = Wl - Cw
    plan = H.plan_hand(chains, W, F, I, B, L, cam, side, shaft={"C": np.zeros(3), "u": H._u(u3), "R": radius * L}, sr=1.0)
    behind = unary_union([f["poly"] for f in plan["forms"] if f["group"] == "back"]) if any(f["group"] == "back" for f in plan["forms"]) else Point(c).buffer(0)
    front = unary_union([f["poly"] for f in plan["forms"] if f["group"] == "front" and f["name"].split("_")[0] != "thumb"]) if plan["forms"] else behind
    thumb = unary_union([f["poly"] for f in plan["forms"] if f["name"].split("_")[0] == "thumb"]) if any(f["name"].split("_")[0] == "thumb" for f in plan["forms"]) else behind
    return behind, front, thumb, [m["pts"] for m in plan["marks"] if "pts" in m]


def armor_plate(center, half_w, n, lame_h, overlap=0.25, curve=0.25, direction="down"):
    """overlapping lames on cross-section arcs -> [(lame polygon, rim line points)] painted in z-order"""
    cx, cy = center; out = []
    for k in range(n):
        y0 = cy + k * lame_h * (1 - overlap) * (1 if direction == "down" else -1)
        top = [(cx + x, y0 + curve * lame_h * (x / half_w) ** 2) for x in np.linspace(-half_w, half_w, 14)]
        bot = [(x, y + lame_h) for x, y in top][::-1]
        out.append((Polygon(top + bot).buffer(0), [(x, y + lame_h - 0.6) for x, y in top]))
    return out if direction == "down" else out[::-1]
