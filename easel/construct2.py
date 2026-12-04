"""Construction template families beyond head/body (data in templates/*.json, from the measured specs in
_research/How-to-draw-books/TEMPLATES/): hand, foot, garment, prop, effect, horror, scene.

Every builder returns (guide pieces, shape items, anchors, report) and records the template values it used with their
provenance (measured / book / estimated) so `check --construction` can say what is still estimated. Our own
implementation; numbers come from our own-words specs with page cites, never from traced illustrations."""
import json, math, os
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely import affinity
from core import pen, BadOp

HERE = os.path.dirname(os.path.abspath(__file__))
COL = {"guide": "#3d8fd6", "axis": "#d98c3d", "anchor": "#16a085", "fold": "#8e44ad"}


def T(name):
    return json.load(open(os.path.join(HERE, "templates", f"{name}.json")))["data"]


def val(x, used=None, key=""):
    """provenance-aware read: {"mean", "sd", "n", "provenance": "measured..."} | {"value"} | [lo, hi] | number"""
    src, v = "book/estimated", x
    if isinstance(x, dict):
        if "mean" in x: v = x["mean"]; src = "measured" if "measured" in str(x.get("provenance", "")) else "book/estimated"
        elif "value" in x: v = x["value"]; src = "measured" if "measured" in str(x.get("provenance", x.get("source", ""))) else "book/estimated"
    elif isinstance(x, list) and len(x) == 3 and isinstance(x[2], int) and x[1] < x[0]:   # [mean, sd, n] measured triple
        v, src = x[0], "measured"
    elif isinstance(x, list) and len(x) == 2 and all(isinstance(q, (int, float)) for q in x):
        v = (x[0] + x[1]) / 2
    if used is not None and src != "measured": used[key] = {"value": v, "source": "estimated", "cites": []}
    return v


def spread(x):
    if isinstance(x, dict) and "sd" in x: return x["sd"]
    if isinstance(x, list) and len(x) == 3 and isinstance(x[2], int): return x[1]
    if isinstance(x, list) and len(x) == 2: return abs(x[1] - x[0]) / 2
    return None


def _u(deg): return np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])


def _line(pts, w, col, op=0.9): return (LineString([tuple(p) for p in pts]).buffer(w / 2), col, op)


# ===================================================================== hand
FINGERS = ("index", "middle", "ring", "little")


def build_hand(wrist, direction, L, pose="relaxed", side=1, sex="f", used=None, w=0.4):
    """palm box -> finger segments (phalanx split) -> curls from the pose; side=+1 thumb on the left of the direction"""
    H = T("hand"); used = used if used is not None else {}
    d = _u(direction); n = np.array([-d[1], d[0]]) * side
    palm_len = val(H["palm"]["len_measured"], used, "hand.palm_len") * L
    pw = H["palm"]["w_knuckles"]["f" if sex == "f" else "m"] * L
    wrist = np.asarray(wrist, float); kc = wrist + d * palm_len
    P = H["poses"].get(pose)
    if P is None: raise BadOp(f"unknown hand pose '{pose}'", f"poses: {', '.join(H['poses'])}")
    ofm = {k: val(v, used, f"hand.{k}_of_middle") for k, v in H["fingers"]["measured_of_middle"].items()}
    mid = H["fingers"]["middle"]; lens = {"middle": mid, "index": mid * ofm["index"], "ring": mid * ofm["ring"], "little": mid * ofm["little"]}
    split = H["fingers"]["phalanx_split"]; fw = 0.13 * L
    pieces, shapes, A = [], [], {"wrist": tuple(wrist)}
    palm = Polygon([tuple(wrist + n * pw * 0.42), tuple(kc + n * pw * 0.5), tuple(kc - n * pw * 0.5), tuple(wrist - n * pw * 0.4)])
    shapes.append(palm); pieces.append((palm.exterior.buffer(w / 2), COL["guide"], 0.9))
    spread_ = P.get("spread", [0, 0, 0, 0]); curls = P["curl"]
    for k, f in enumerate(FINGERS):
        off = (0.375 - k * 0.25) * pw * 0.95; sag = H["knuckle_arc"]["sagitta_open"] * L * (1 - (2 * k / 3 - 1) ** 2)
        base = kc + n * off + d * sag; ang = direction - side * spread_[k] if k < len(spread_) else direction
        pts = [base]; a = ang
        for j, (s_, c_) in enumerate(zip(split, curls[f[0]])):
            a = a - side * c_   # each joint's curl bends the next segment toward the palm side
            pts.append(pts[-1] + _u(a) * s_ * lens[f] * L)
        pieces.append(_line(pts, w, COL["guide"])); A[f"knuckle_{f}"] = tuple(base); A[f"tip_{f}"] = tuple(pts[-1])
        for p_ in pts[1:-1]: pieces.append((Point(p_).buffer(w * 1.2), COL["anchor"], 0.9))
        wf = fw * (H["fingers"]["little_width"] if f == "little" else 1.0)
        shapes.append(pen.tube([tuple(p) for p in pts], [wf / 2 * 1.0, wf / 2 * 0.95, wf / 2 * 0.88, wf / 2 * H["fingers"]["taper_tip"]], round=0.6)[0])
    th = H["thumb"]; ta = P.get("thumb", [35, 10, 10]); tb = wrist + d * palm_len * 0.18 + n * pw * 0.45
    pts = [tb]; a = direction + side * ta[0]
    for j, s_ in enumerate((th["meta_len"], th["prox"], th["dist"])):
        if j: a -= side * ta[j]
        pts.append(pts[-1] + _u(a) * s_ * L)
    pieces.append(_line(pts, w, COL["guide"])); A["thumb_tip"] = tuple(pts[-1])
    shapes.append(pen.tube([tuple(p) for p in pts], [fw * 0.62, fw * 0.6, fw * 0.55, fw * 0.45], round=0.6)[0])
    rep = {"L": L, "lengths_L": {f: round(lens[f], 3) for f in FINGERS}, "palm_L": round(palm_len / L, 3)}
    return pieces, unary_union(shapes).buffer(0.2 * w).buffer(-0.2 * w), A, rep


def hand_checks(rep, hu=None, style="anime", used=None):
    H = T("hand"); probs = []
    lens = rep["lengths_L"]
    if not (lens["middle"] > lens["ring"] > lens["index"] > lens["little"]) and not (lens["middle"] > lens["index"] >= lens["ring"] > lens["little"]):
        probs.append({"code": "FINGER_ORDER", "where": "hand", "severity": "FAIL", "detail": f"finger lengths {lens}: middle must be longest, little shortest", "fix": "use the hand template"})
    if hu:
        want = H["size"]["L_hu"].get(style, 0.7) * hu; e = abs(rep["L"] - want) / want
        if e > 0.3: probs.append({"code": "HAND_SIZE", "where": "hand", "severity": "FAIL", "detail": f"hand length {rep['L']:.1f} vs template {want:.1f} ({e * 100:.0f}% off)", "fix": "hand length = L_hu x head height"})
        elif e > 0.15: probs.append({"code": "HAND_SIZE", "where": "hand", "severity": "WARN", "detail": f"hand {e * 100:.0f}% off the template", "fix": "hand length = L_hu x head height"})
    return probs


# ===================================================================== foot
def build_foot(ankle, toe_dir, F, side=1, w=0.4):
    Ft = T("foot"); b = Ft["box"]; a = np.asarray(ankle, float); d = _u(toe_dir); up = np.array([0, -1.0])
    heel = a - d * b["heel_back"] * F + np.array([0, b["ankle_h"] * F])
    ball = heel + d * (1 - b["toe_block"]) * F; toe = heel + d * F
    arch = heel + d * Ft["arch"]["at"] * F + up * Ft["arch"]["lift"] * F * 0.5
    sole = [heel, heel + d * 0.15 * F, arch, ball, toe]
    ins = heel + d * Ft["instep"]["at"] * F + up * Ft["instep"]["h"] * F    # measured instep peak (DATA/characters, side barefoot n=20)
    top = [toe + up * 0.07 * F, ball + up * 0.11 * F, ins, a + d * 0.1 * F + up * 0.02 * F, a - d * 0.1 * F]
    shape = Polygon([tuple(p) for p in sole + top]).buffer(0)
    pieces = [(shape.exterior.buffer(w / 2), COL["guide"], 0.9), _line([heel, toe], w * 0.7, COL["axis"])]
    A = {"heel": tuple(heel), "ball": tuple(ball), "toe": tuple(toe), "arch": tuple(arch), "ankle": tuple(a),
         "malleolus_in": tuple(a + up * Ft["malleolus"]["inner_above_outer"] * F), "malleolus_out": tuple(a)}
    for p in A.values(): pieces.append((Point(p).buffer(w * 1.4), COL["anchor"], 0.9))
    return pieces, shape, A, {"F": F}


# ===================================================================== garments (offsets from doll anchors)
def build_garment(F, kind, used=None, ease=None, length=None, w=0.4, eye_level_y=None):
    """top / skirt / trousers / coat / belt / wrap from the doll: shape + hem line + fold lines + anchors"""
    import figure as FG
    if isinstance(kind, str) and kind.startswith("shell:"):   # Phase 8: "type": "shell:dress" on construct_garment builds from the body surface (garment.py) on a rigged figure; every other kind is the legacy doll path, unchanged
        import garment as GM
        if not F["meta"].get("rig"): raise BadOp("a shell garment needs a rigged figure", 'add "rig": {} to the figure op, or use the legacy types (top, coat, skirt, trousers, belt, wrap)')
        M = GM.build(F, {"type": kind[6:]}); shape = GM.silhouette(M); hu = F["meta"]["hu"]
        A = {"neckline_dip": tuple(M.t_torso.map2([[GM.FRONT, M.u_top_fn(GM.FRONT)]])[0][0])} if M.t_exists("torso") else {}
        pieces = [(LineString(M.t_torso.line(np.c_[np.linspace(2, 178, 89), [M.u_top_fn(float(x)) for x in np.linspace(2, 178, 89)]])[0]).buffer(w / 2), COL["guide"], .9)] if M.t_exists("torso") else []
        rep = {"kind": kind, "hem_H_frac": None, "shell": M.report}
        return pieces, shape, [], A, rep
    G = T("garments"); used = used if used is not None else {}
    J = {k: np.asarray(v, float) for k, v in F["joints"].items()}; meta = F["meta"]; hu = meta["hu"]; bd = FG.BUILDS[meta["build"]]
    ground = J["an_n"][1] + 0.12 * hu; Hgt = ground - J["crown"][1]; y_at = lambda frac: J["crown"][1] + frac * Hgt
    tor = FG.torso_polygon({k: tuple(v) for k, v in J.items()}, meta, bd)
    limb = lambda b, a, c, kind_: FG.limb_polygon(J[a], J[c], kind_, hu, (J["neck"] + J["waist"]) / 2 if "arm" in kind_ else J["pelvis"], 0.0, bd["limb"] * (bd.get("arm", 1.0) if "arm" in kind_ else 1.0))[0]
    e = (ease if ease is not None else val(G["ease"].get({"top": "shirt", "skirt": "shirt", "coat": "coat", "trousers": "tee"}.get(kind, "tee"), 0.06), used, f"garment.ease.{kind}")) * hu
    pieces, folds, A, rep = [], [], {}, {"kind": kind}
    eye_y = eye_level_y if eye_level_y is not None else J["head_c"][1]
    def hem(y, x0, x1):   # the hem follows a cross-section ellipse: below the eye level it bows down toward us
        t = np.linspace(0, math.pi, 24); bow = 1 if y > eye_y else -1
        return [(x0 + (x1 - x0) * (1 - math.cos(q)) / 2, y + bow * (x1 - x0) * 0.09 * math.sin(q)) for q in t]
    if kind in ("top", "coat"):
        frac = val(G["top"]["hem_H_frac"], used, "garment.top.hem_H_frac") if kind == "top" else None
        if kind == "coat":
            cuff = val(G["top"]["long_cuff_H_frac"], used, "garment.cuff_H_frac")   # measured relations: cardigan hem = cuff height, coat hem = cuff + 0.04 H
            y_h = {"cardigan": y_at(cuff), "cuff": y_at(cuff + 0.04), "mid_thigh": J["kn_n"][1] - 0.6 * hu}.get(length or "cuff", J["kn_n"][1] + 0.2 * hu)
        else: y_h = y_at(frac) if not length else (J["waist"][1] if length == "cropped" else y_at(frac))
        sleeve = {"cap": 0.25, "short": 0.5, "elbow": 1.0, "long": 2.0}.get("long" if kind == "coat" else "short", 0.5)
        arms = []
        for s in ("n", "f"):
            ua = limb("u", f"sh_{s}", f"el_{s}", "upper_arm")
            if sleeve >= 2.0: ua = unary_union([ua, limb("f", f"el_{s}", f"wr_{s}", "forearm")])
            else: ua = ua.intersection(Point(J[f"sh_{s}"]).buffer(np.hypot(*(J[f"el_{s}"] - J[f"sh_{s}"])) * sleeve))
            arms.append(ua)
        body = unary_union([tor] + arms)
        if kind == "coat": body = unary_union([body, limb("t", "hip_n", "kn_n", "thigh"), limb("t", "hip_f", "kn_f", "thigh"),
                                                 Polygon([tuple(J["hip_n"]), tuple(J["hip_f"]), tuple(J["kn_f"]), tuple(J["kn_n"])]).convex_hull])
        bb = body.bounds; cut = Polygon([(bb[0] - 50, bb[1] - 50), (bb[2] + 50, bb[1] - 50)] + hem(y_h, bb[2] + 50, bb[0] - 50))
        shape = body.buffer(e).intersection(cut.buffer(0))
        A["hem"] = (float((bb[0] + bb[2]) / 2), float(y_h)); rep["hem_H_frac"] = round((y_h - J["crown"][1]) / Hgt, 3)
        xs = shape.bounds; pieces.append(_line(hem(y_h, xs[0], xs[2]), w, COL["guide"]))
        pins = ["el_n", "el_f"] + ([{"pull": ["sh_f", "waist"], "n": 2}] if kind == "top" else [])
    elif kind == "skirt":
        frac = val(G["skirt"]["hem_H_frac"], used, "garment.skirt.hem_H_frac"); y_h = y_at(frac)
        waist_hw = bd["waist"] * hu * 1.05 + e; flare = 0.35 * hu + (y_h - J["waist"][1]) * 0.42
        c = J["waist"]; poly = [(c[0] - waist_hw, c[1]), (c[0] + waist_hw, c[1])] + hem(y_h, c[0] + flare + waist_hw, c[0] - flare - waist_hw)
        shape = Polygon(poly).buffer(0)
        n_ = 7; vp = np.array([c[0], c[1] - val(G["skirt"]["vp_above_waist_widths"], used, "garment.skirt.vp") * 2 * waist_hw])   # pleats aim at a VP above the waist
        hm = hem(y_h, c[0] - flare - waist_hw, c[0] + flare + waist_hw)
        for k in range(1, n_):
            p_ = np.asarray(hm[int(k * (len(hm) - 1) / n_)]); top = vp + (p_ - vp) * ((c[1] + 0.15 * hu - vp[1]) / (p_[1] - vp[1]))
            folds.append([tuple(top), tuple(p_)])
        A["hem"] = (float(c[0]), float(y_h)); rep["hem_H_frac"] = round(frac, 3); pieces.append(_line(hm, w, COL["guide"]))
        pins = []
    elif kind == "trousers":
        legs = [unary_union([limb("t", f"hip_{s}", f"kn_{s}", "thigh"), limb("c", f"kn_{s}", f"an_{s}", "calf")]) for s in ("n", "f")]
        top_ = Polygon([tuple(J["waist"] + [-bd["waist"] * hu * 1.2, 0]), tuple(J["waist"] + [bd["waist"] * hu * 1.2, 0]), tuple(J["hip_f"]), tuple(J["hip_n"])]).convex_hull
        shape = unary_union(legs + [top_, tor.intersection(box(-1e4, J["waist"][1], 1e4, 1e4))]).buffer(e)
        A["crotch"] = tuple(J["pelvis"] + [0, val(G["trousers"]["crotch_below_pelvis_hu"], used, "garment.trousers.crotch") * hu]); rep["hem_H_frac"] = None
        pins = ["kn_n", "kn_f", {"pull": ["pelvis", "kn_n"], "n": 2}]
    elif kind == "belt":
        bw = val(G["band"]["belt_w_hu"], used, "garment.belt_w") * hu; c = J["waist"] + (J["pelvis"] - J["waist"]) * 0.35
        shape = tor.buffer(val(G["band"]["squeeze_units"], used, "garment.band_squeeze") * 0.5).intersection(box(-1e4, c[1] - bw / 2, 1e4, c[1] + bw / 2))
        A["buckle"] = tuple(c); rep["hem_H_frac"] = None; pins = []
    elif kind == "wrap":
        s = "n"; a, b_ = J[f"el_{s}"], J[f"wr_{s}"]; fa = limb("f", f"el_{s}", f"wr_{s}", "forearm").buffer(0.4)
        pitch = val(G["wrap"]["pitch_hu"], used, "garment.wrap_pitch") * hu; dd = (b_ - a) / np.hypot(*(b_ - a)); nn = np.array([-dd[1], dd[0]])
        bands = []
        for k in range(int(np.hypot(*(b_ - a)) * 0.6 / pitch)):
            c0 = b_ - dd * (k + 0.5) * pitch
            bands.append(Polygon([tuple(c0 - nn * 30 - dd * pitch * 0.35), tuple(c0 + nn * 30 + dd * pitch * 0.15), tuple(c0 + nn * 30 + dd * pitch * 0.75), tuple(c0 - nn * 30 + dd * pitch * 0.25)]))
        shape = unary_union(bands).intersection(fa); A["wrap_top"] = tuple(b_ - dd * np.hypot(*(b_ - a)) * 0.6); rep["hem_H_frac"] = None; pins = []
    else:
        raise BadOp(f"unknown garment '{kind}'", "top, coat, skirt, trousers, belt, wrap (armor: armor_plate op)")
    if pins:
        try:
            fl = FG.folds_for({k: tuple(v) for k, v in J.items()}, meta, shape, pins, "soft")
            folds += [list(map(tuple, f)) for f, _ in fl]
        except Exception:
            pass
    for f in folds: pieces.append(_line(f, w * 0.6, COL["fold"], 0.7))
    for p in A.values(): pieces.append((Point(p).buffer(w * 1.5), COL["anchor"], 0.9))
    return pieces, shape, folds, A, rep


def garment_checks(rep, used=None):
    G = T("garments"); probs = []
    k = rep["kind"]
    if k in ("top", "skirt") and rep.get("hem_H_frac") is not None:
        t = G["top" if k == "top" else "skirt"]["hem_H_frac"]; m, sd = t["mean"], t["sd"]
        if abs(rep["hem_H_frac"] - m) > 3 * sd:
            probs.append({"code": "HEM_H", "where": k, "severity": "WARN", "detail": f"{k} hem at {rep['hem_H_frac']:.3f} H vs measured {m} +- {sd} (n={t['n']})",
                          "fix": "fine for a deliberate design; the measured books put it there"})
    return probs


# ===================================================================== props (parts on one axis)
def prop_parts(kind, variant="historical", used=None):
    """-> list of weapon-op parts with lengths as fractions of the total (from the measured prop template)"""
    P = T("props"); t = P["types"].get(kind)
    if t is None: raise BadOp(f"unknown prop '{kind}'", f"types: {', '.join(P['types'])}")
    Dg = P["distributions"].get(P["type_groups"].get(f"{kind}/{variant}") or P["type_groups"].get(kind, ""), None)
    med = lambda k, d_: float(Dg[k]["median"]) if Dg and k in Dg and Dg[k].get("n", 0) >= 5 else d_
    grp = P["type_groups"].get(f"{kind}/{variant}") or P["type_groups"].get(kind)
    if kind in ("sword", "dagger", "greatsword"):
        guard_l = med("guard_len_frac", 0.1); hilt = med("hilt_frac_incl_pommel", 0.2) + guard_l / 2   # the guard's flare straddles the hilt/blade boundary
        if kind == "greatsword": hilt = 1 - val(t["blade_frac"], used, "prop.greatsword.blade_frac")
        guard_span = med("guard_width_over_len", 0.14); grip = hilt * 0.62; pommel = max(0.02, hilt - grip - 0.03)
        return [{"part": "pommel", "len": pommel, "width": guard_span * 0.18, "material": "brass"},
                {"part": "grip", "len": grip, "width": 0.018, "material": "leather_wrap", "wrap": "helix"},
                {"part": "guard", "len": 0.03, "width": guard_span / 2, "material": "brass"},
                {"part": "blade", "len": 1 - hilt, "width": med("blade_width_over_len", 0.056) / 2, "material": "steel"}], {"hilt_frac": hilt, "guard_span_frac": guard_span, "_group": grp}
    if kind in ("spear", "staff", "tool", "axe"):
        head = med("head_frac", 0.25 if kind == "axe" else 0.0) if (kind != "staff" or variant == "magic") else 0.0
        if kind == "tool": head = val(t["head_frac"], used, "prop.tool.head_frac")
        butt = val(t.get("butt_frac", 0.03), used, f"prop.{kind}.butt"); collar = val(t.get("collar_frac", 0.04), used, f"prop.{kind}.collar")
        shaft_hw = med("shaft_width_over_len", 0.028) / 2
        parts = [{"part": "cap", "len": butt, "width": shaft_hw * 1.2, "material": "brass"},
                 {"part": "shaft", "len": 1 - butt - head - (collar if head else 0), "width": shaft_hw, "material": "wood_haft"}]
        if head:
            parts += [{"part": "collar", "len": collar, "width": shaft_hw * 1.4, "material": "brass"},
                      {"part": "head" if kind == "axe" else "blade", "len": head, "width": 0.05 if kind == "axe" else 0.03, "material": "steel"}]
        return parts, {"head_frac": head, "_group": grp}
    raise BadOp(f"prop '{kind}' is not axial", "lantern / candlestick / book use build_prop_shape")


def build_prop_shape(kind, at, size, used=None, w=0.4):
    """non-axial props: lantern, candlestick, book -> (pieces, shapes {name: geom}, anchors, report)"""
    P = T("props")["types"][kind]; x, y = at; g = lambda k: val(P[k], used, f"prop.{kind}.{k}")
    S, A = {}, {}
    if kind == "lantern":
        h = size; wd = g("w_over_h") * h; cap = g("cap_frac") * h; base = g("base_frac") * h; glass = h - cap - base
        S["base"] = box(x - wd / 2, y - base, x + wd / 2, y); S["glass"] = box(x - wd * 0.42, y - base - glass, x + wd * 0.42, y - base)
        S["cap"] = Polygon([(x - wd / 2, y - base - glass), (x + wd / 2, y - base - glass), (x + wd * 0.2, y - h), (x - wd * 0.2, y - h)])
        A.update({"flame": (x, y - base - glass * 0.45), "handle": (x, y - h)}); rep = {"glass_frac": glass / h}
    elif kind == "candlestick":
        h = size; candle = g("candle_frac") * h; bw = h * 0.5; stem = g("stem_over_base") * bw; pan = g("pan_over_base") * bw
        S["base"] = Polygon([(x - bw / 2, y), (x + bw / 2, y), (x + stem, y - h * 0.08), (x - stem, y - h * 0.08)])
        S["stem"] = box(x - stem / 2, y - (h - candle) + h * 0.04, x + stem / 2, y - h * 0.08)
        S["pan"] = box(x - pan / 2, y - (h - candle) + h * 0.01, x + pan / 2, y - (h - candle) + h * 0.05)
        S["candle"] = box(x - stem * 0.6, y - h, x + stem * 0.6, y - (h - candle) + h * 0.01)
        fl = g("flame_over_candle") * candle; A["flame"] = (x, y - h - fl * 0.5)
        S["flame"] = Polygon([(x, y - h - fl), (x + stem * 0.5, y - h - fl * 0.3), (x, y - h), (x - stem * 0.5, y - h - fl * 0.3)]); rep = {"candle_frac": candle / h}
    elif kind == "book":
        h = size; wd = g("w_over_h") * h; sp = g("spine_over_w") * wd; ov = g("overhang_over_h") * h
        S["cover"] = box(x - wd / 2, y - h, x + wd / 2, y); S["pages"] = box(x - wd / 2 + sp, y - h + ov, x + wd / 2 - ov, y - ov)
        S["spine"] = box(x - wd / 2, y - h, x - wd / 2 + sp, y); A["spine"] = (x - wd / 2 + sp / 2, y - h / 2); rep = {"w_over_h": wd / h}
    else:
        raise BadOp(f"no shape builder for '{kind}'", "lantern, candlestick, book")
    pieces = [(g_.exterior.buffer(w / 2), COL["guide"], 0.9) for g_ in S.values() if g_.geom_type == "Polygon"]
    return pieces, S, A, rep


def prop_checks(kind, rep, used=None):
    """against the weapon-profile distribution of the prop's group (p10-p90 of up to 67 weapons), else the type's own mean +- sd"""
    Pt = T("props"); P = Pt["types"].get(kind, {}); probs = []; D = Pt["distributions"].get(rep.get("_group") or Pt["type_groups"].get(kind, ""), {})
    key_map = {"hilt_frac": "hilt_frac_incl_pommel", "head_frac": "head_frac", "guard_span_frac": "guard_width_over_len"}
    for k, v in rep.items():
        if k.startswith("_"): continue
        dk = D.get(key_map.get(k, k))
        if dk and dk.get("n", 0) >= 5:
            slack = 0.05 if k == "hilt_frac" else 0.0    # hilt_frac includes half the guard flare
            if not dk["p10"] - 0.02 <= v - slack <= dk["p90"] + 0.02:
                probs.append({"code": "PROP_RATIO", "where": f"{kind}.{k}", "severity": "WARN", "detail": f"{k} {v:.3f} is outside the profiled weapons' p10-p90 {dk['p10']}-{dk['p90']} (n={dk['n']})",
                              "fix": "a fantasy variant may be what you want (variant: fantasy); otherwise follow the distribution"})
            continue
        t = P.get(k)
        if isinstance(t, dict) and "mean" in t and abs(v - t["mean"]) > 2.5 * t["sd"]:
            probs.append({"code": "PROP_RATIO", "where": f"{kind}.{k}", "severity": "WARN", "detail": f"{k} {v:.3f} vs measured {t['mean']} +- {t['sd']} (n={t['n']})", "fix": "follow the template or pick a variant"})
    return probs


# ===================================================================== effects (procedural parameter sets with anti-stamp rules)
def build_effect(kind, at, size, rng, used=None):
    """-> (strokes [{"points", "widths"}], fills [geom], report). Long-tailed sizes, irregular gaps (anti-stamp)."""
    E = T("effects"); t = E.get(kind)
    if t is None: raise BadOp(f"unknown effect '{kind}'", f"effects: {', '.join(k for k in E if k not in ('template', 'anti_stamp', 'checks'))}")
    c = np.asarray(at, float); strokes, fills = [], []
    def lt(n, lo, hi):   # long-tailed sizes: many small, few large
        return lo + (hi - lo) * rng.pareto(2.2, n).clip(0, 4) / 4
    if kind == "sparkle":
        n = 18; sz = lt(n, *t["size"]); pts = []
        while len(pts) < n:
            p = c + rng.normal(0, size * 0.35, 2)
            if all(np.hypot(*(p - q)) >= t["min_gap"] for q in pts): pts.append(p)
        for p, s in zip(pts, sz):
            fills.append(Polygon([tuple(p + _u(a) * (s if k % 2 == 0 else s * 0.22)) for k, a in enumerate(np.arange(0, 360, 45))]))
        rep = {"positions": [list(p) for p in pts], "sizes": sz.tolist()}
    elif kind == "debris":
        n = 22; sz = lt(n, 0.6, 4.0); sp = val(t["spread_deg"], used, "effect.debris.spread"); ang = rng.uniform(-sp / 2, sp / 2, n) - 90
        dist = rng.uniform(0.2, 1.0, n) ** 0.7 * size; pts = [c + _u(a) * d for a, d in zip(ang, dist)]
        for p, s, a in zip(pts, sz, ang):
            fills.append(affinity.rotate(Polygon([(p[0] - s, p[1]), (p[0], p[1] - s * 0.6), (p[0] + s * 0.8, p[1] + s * 0.3), (p[0] - s * 0.2, p[1] + s * 0.5)]), rng.uniform(0, 180), origin=tuple(p)))
            strokes.append({"points": [list(p - _u(a) * s * 1.2), list(p - _u(a) * s * 2.4)], "widths": [s * 0.25, 0.05]})
        rep = {"positions": [list(p) for p in pts], "sizes": sz.tolist()}
    elif kind == "lightning":
        def bolt(a, b, depth, wdt):
            pts = [a]; seg = 7
            for k in range(1, seg):
                q = a + (b - a) * k / seg; nrm = np.array([-(b - a)[1], (b - a)[0]]) / (np.hypot(*(b - a)) or 1)
                pts.append(q + nrm * rng.normal(0, t["jag"] * np.hypot(*(b - a)) / seg))
            pts.append(b); strokes.append({"points": [list(p) for p in pts], "widths": list(np.linspace(wdt, wdt * 0.3, len(pts)))})
            if depth < t["depth"]:
                for _ in range(max(1, int(t["branches"] * t["branch_decay"] ** depth))):
                    i = rng.integers(1, len(pts) - 1); L_ = np.hypot(*(b - a)) * t["branch_decay"]
                    ang = math.degrees(math.atan2(*(b - a)[::-1])) + rng.choice([-1, 1]) * rng.uniform(20, 45)
                    bolt(pts[i], pts[i] + _u(ang) * L_ * rng.uniform(0.4, 0.8), depth + 1, wdt * 0.55)
        bolt(c, c + np.array([rng.uniform(-0.2, 0.2) * size, size]), 0, t["trunk_w"] * 0.4); rep = {"strokes": len(strokes)}
    elif kind == "fire":
        n = int(rng.integers(t["tongues"][0], t["tongues"][1] + 1)); xs = np.sort(rng.uniform(-0.5, 0.5, n)) * size * 0.6
        for k, x0 in enumerate(xs):
            h = size * rng.uniform(0.5, 1.0) * (1 - abs(x0) / size); wdt = size * rng.uniform(0.12, 0.22)
            base = c + [x0, 0]; tip = base + [rng.normal(0, wdt * 0.6), -h]
            fills.append(Polygon([tuple(base - [wdt, 0]), tuple(base + [-wdt * 0.2, -h * 0.5] + [rng.normal(0, 2), 0]), tuple(tip),
                                  tuple(base + [wdt * 0.6, -h * 0.45]), tuple(base + [wdt, 0])]).buffer(0))
        rep = {"tongues": n}
    elif kind == "water":
        n = 26; d = np.asarray(t["droplet_dist"], float); d = d / d.sum(); kinds = rng.choice([3, 1.8, 0.8], n, p=d[::-1] / d[::-1].sum())
        pts = [c + rng.normal(0, size * 0.4, 2) for _ in range(n)]
        for p, s in zip(pts, kinds):
            fills.append(Polygon([(p[0], p[1] - s * 1.6), (p[0] + s, p[1]), (p[0], p[1] + s), (p[0] - s, p[1])]).buffer(s * 0.3))
        rep = {"positions": [list(p) for p in pts], "sizes": kinds.tolist()}
    elif kind == "wind":
        n = int(rng.integers(t["arcs"][0], t["arcs"][1] + 1))
        for k in range(n):
            y0 = c[1] + (k - n / 2) * size * rng.uniform(0.12, 0.3); r = size * rng.uniform(0.4, 0.9); a0 = rng.uniform(190, 230)
            pts = [(c[0] + r * math.cos(math.radians(a)) * 1.6, y0 + r * 0.3 * math.sin(math.radians(a))) for a in np.linspace(a0, a0 + 120, 20)]
            strokes.append({"points": [list(p) for p in pts], "widths": list(np.interp(np.linspace(0, 1, 20), [0, 0.6, 1], [0.2, 1.0, 0.1]))})
        rep = {"arcs": n}
    elif kind == "aura":
        for k in range(5):
            r = size * (0.5 + 0.13 * k + rng.uniform(-0.03, 0.03)); a = np.linspace(0, 2 * math.pi, 60)
            jit = 1 + 0.08 * np.sin(a * rng.integers(5, 9) + rng.uniform(0, 6))
            pts = np.c_[c[0] + r * jit * np.cos(a), c[1] + r * 1.25 * jit * np.sin(a)]
            strokes.append({"points": pts.tolist(), "widths": [0.6 - 0.08 * k] * len(pts)})
        rep = {"rings": 5}
    else:
        raise BadOp(f"effect '{kind}' maps to its own op", "speedlines / focuslines / burst / fog / trail: use those ops (template defaults apply)")
    return strokes, fills, rep


def stamp_check(rep, kind):
    """anti-stamp: spacing and size must vary (book [HR] p112)"""
    A = T("effects")["anti_stamp"]; probs = []
    if rep.get("positions") and len(rep["positions"]) > 4:
        P = np.asarray(rep["positions"]); from scipy.spatial import cKDTree
        d, _ = cKDTree(P).query(P, 2); nn = d[:, 1]; cv = float(nn.std() / (nn.mean() + 1e-9))
        sz = np.asarray(rep.get("sizes", [1])); scv = float(sz.std() / (sz.mean() + 1e-9))
        if cv < A["spacing_cv_min"]: probs.append({"code": "EFFECT_STAMP", "where": kind, "severity": "WARN", "detail": f"spacing CV {cv:.2f} < {A['spacing_cv_min']}: stamped", "fix": "irregular gaps"})
        if scv < A["spike_len_cv_min"]: probs.append({"code": "EFFECT_STAMP", "where": kind, "severity": "WARN", "detail": f"size CV {scv:.2f} < {A['spike_len_cv_min']}: stamped", "fix": "long-tailed sizes"})
    return probs


# ===================================================================== horror
def build_eye_glow(at, head_w, used=None):
    Hh = T("horror")["eye_glow"]; ew = val(Hh["eye_w_over_head"], used, "horror.eye_w") * head_w
    steps = int(val(Hh["glow_steps"], used, "horror.glow_steps") + 0.5); rr = val(Hh["glow_r_over_eye_h"], used, "horror.glow_r")
    pieces = []
    for s in (-1, 1):
        c = np.asarray(at, float) + [s * ew * 1.1, 0]
        for k in range(steps, 0, -1): pieces.append((Point(c).buffer(ew * 0.35 * (1 + (rr - 1) * k / steps)), k / steps))
        pieces.append((affinity.scale(Point(c).buffer(ew / 2), 1.0, 0.45), 0.0))
    return pieces, {"eye_w": ew}


def distort(g, op_, used=None):
    """'precisely wrong': one or two operators on a human shape (elongate / misplace)"""
    D = T("horror")["distort"]
    if op_ == "elongate":
        k = val(D["elongate"], used, "horror.elongate"); b = g.bounds
        return affinity.scale(g, 1.0, k, origin=((b[0] + b[2]) / 2, b[1]))
    if op_ == "misplace":
        return affinity.translate(g, 0, val(D["misplace_hu"], used, "horror.misplace") * (g.bounds[3] - g.bounds[1]))
    raise BadOp(f"unknown distort '{op_}'", "elongate, misplace")


# ===================================================================== scene
def build_scene(kind, W, H, camera="eye", points=1, used=None, w=0.6, eye_horizon=None):
    """perspective (horizon from the camera mood, VPs, radiating lines) / room / values / focal guides + anchors"""
    S = T("scene"); pieces, A, rep = [], {}, {}
    hf = (eye_horizon if eye_horizon is not None else S["camera"][camera]["default"]) if camera == "eye" else val(S["camera"][camera]["horizon_frac"], used, f"scene.camera.{camera}")
    hy = H * min(max(hf, -0.2), 1.2); A["horizon_l"] = (0.0, hy); A["horizon_r"] = (float(W), hy); rep["horizon_frac"] = hf
    if kind in ("perspective", "room"):
        if points == 1:
            vx = W * val(S["perspective"]["one_point_measured"]["vp_x_frac"], used, "scene.vp_x"); vps = [(vx, hy)]
        else:
            gap = val(S["perspective"]["two_point_vp_gap_W"], used, "scene.vp_gap") * W; vps = [(W / 2 - gap / 2 * 1.4, hy), (W / 2 + gap / 2 * 1.4, hy)]
        for i, v in enumerate(vps):
            A[f"vp{i}"] = v
            for a in np.linspace(0, 360, 25)[:-1]:
                pieces.append(_line([v, (v[0] + math.cos(math.radians(a)) * 2 * W, v[1] + math.sin(math.radians(a)) * 2 * W)], w * 0.5, COL["guide"], 0.4))
        pieces.append(_line([(0, hy), (W, hy)], w * 1.5, COL["axis"]))
        if kind == "room":
            bw = val(S["room"]["back_wall_w_frac"], used, "scene.room.back_wall") * W; bh = bw * H / W; v = vps[0]
            x0, x1 = v[0] - bw * 0.5, v[0] + bw * 0.5; y0, y1 = hy - bh * 0.55, hy + bh * 0.45
            back = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]; pieces.append(_line(back + back[:1], w * 1.2, COL["guide"]))
            for p in back: pieces.append(_line([p, (v[0] + (p[0] - v[0]) * 4, v[1] + (p[1] - v[1]) * 4)], w, COL["guide"]))
            fh = val(S["room"]["focal_feature_h_frac"], used, "scene.room.focal_h") * H
            A.update({"back_wall_tl": back[0], "back_wall_br": back[2], "floor_line": (v[0], y1),
                      "focal_feature": (x0 + bw * 0.62, y1 - fh / 2)})
            pieces.append((box(x0 + bw * 0.62 - fh * 0.3, y1 - fh, x0 + bw * 0.62 + fh * 0.3, y1).exterior.buffer(w), COL["anchor"], 0.8))
            rep["back_wall_frac"] = bw / W
    if kind == "focal":
        for fx_ in S["focal"]["points"]:
            for fy in S["focal"]["points"]:
                A[f"power_{fx_}_{fy}"] = (W * fx_, H * fy); pieces.append((Point(W * fx_, H * fy).buffer(w * 4).exterior.buffer(w / 2), COL["anchor"], 0.9))
    if kind == "values":
        v = S["values"]["three"]; rep["values"] = {k: val(x, used, f"scene.values.{k}") for k, x in v.items()}
    return pieces, A, rep


def camera_check(rep, camera):
    S = T("scene"); c = S["camera"]["check"]; hf = rep.get("horizon_frac")
    if hf is None: return []
    bad = (camera == "low" and hf <= c["low_gt"]) or (camera == "high" and hf >= c["high_lt"]) or (camera == "eye" and not 0.333 <= hf <= 0.667)
    return [{"code": "CAMERA_HORIZON", "where": camera, "severity": "WARN", "detail": f"horizon at {hf:.2f} H does not read as a {camera} camera", "fix": "low > 0.67 H, high < 0.33 H"}] if bad else []


# ===================================================================== spatial props and architecture (phase 28)
# Builders return Parts in local metres (perspective.py); the handlers put them in the world through a camera, so every
# shape here reprojects when the camera changes. Real-world sizes are in templates/props.json (`prop3d`, estimated).
def _p3():
    import perspective as PS
    return PS


def _hinged(part, axis_a, axis_dir, deg):
    """rotate a part about a hinge axis; a door, lid or shutter is a Part moved by its hinge, not redrawn"""
    PS = _p3(); a = np.asarray(axis_a, float); k = PS.unit(axis_dir); t = math.radians(deg); c, s = math.cos(t), math.sin(t)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], float)
    R = np.eye(3) * c + K * s + np.outer(k, k) * (1 - c)
    return part.transform(R, a - R @ a)


def _legs(prefix, w, d, h, leg, material, at_y=0.0, cyl=False):
    PS = _p3(); parts = []
    for name, sx, sz in (("fl", -1, -1), ("fr", 1, -1), ("bl", -1, 1), ("br", 1, 1)):
        x, z = sx * (w / 2 - leg / 2), sz * (d / 2 - leg / 2)
        parts.append(PS.cylinder(f"{prefix}_{name}", leg / 2, h, material, at=(x, at_y, z), n=12, group="legs") if cyl else PS.box(f"{prefix}_{name}", leg, h, leg, material, at=(x, at_y, z), group="legs"))
    return parts


def build_prop3d(kind, spec):
    """-> [Part] local coordinates: footprint centred on x/z, base on y=0, front toward -z. `spec` overrides template dims."""
    PS = _p3(); t = T("props")["prop3d"]["types"]
    if kind not in t: raise BadOp(f"unknown prop3d type '{kind}'", f"types: {', '.join(sorted(t))}, or use \"component\"")
    P = dict(t[kind], **{k: v for k, v in spec.items() if k in t[kind] or k in ("open", "wear")}); mat = spec.get("material"); parts = []
    if kind == "table":
        m = mat or "wood"; w, d, h, tt, leg, ap = P["w"], P["d"], P["h"], P["top_t"], P["leg"], P["apron"]
        top = PS.box("top", w, tt, d, m, at=(0, h - tt, 0), patterns={"top": {"kind": "planks", "spacing": 0.16, "axis": "v", "opacity": 0.5}})
        parts += [top] + _legs("leg", w - 0.06, d - 0.06, h - tt, leg, m)
        parts += [PS.box("apron_f", w - 0.14, ap, 0.02, m, at=(0, h - tt - ap, -(d / 2 - 0.05)), detail=1, group="apron"),
                  PS.box("apron_b", w - 0.14, ap, 0.02, m, at=(0, h - tt - ap, d / 2 - 0.05), detail=1, group="apron"),
                  PS.box("apron_l", 0.02, ap, d - 0.14, m, at=(-(w / 2 - 0.05), h - tt - ap, 0), detail=1, group="apron"),
                  PS.box("apron_r", 0.02, ap, d - 0.14, m, at=(w / 2 - 0.05, h - tt - ap, 0), detail=1, group="apron")]
        top.support = {"top": top.support["top"]}
    elif kind == "chair":
        m = mat or "wood"; s, sh, bh, leg, n = P["seat"], P["seat_h"], P["back_h"], P["leg"], int(P["slats"])
        seat = PS.box("seat", s, 0.035, s, m, at=(0, sh - 0.035, 0)); parts.append(seat)
        parts += _legs("leg", s - 0.04, s - 0.04, sh - 0.035, leg, m)
        for sg, nm in ((-1, "l"), (1, "r")):
            parts.append(PS.box(f"post_{nm}", leg, bh - sh, leg, m, at=(sg * (s / 2 - leg / 2 - 0.02), sh, s / 2 - leg / 2 - 0.02), group="post"))
        for i in range(n):
            y = sh + (bh - sh) * (0.3 + 0.62 * (i + 0.5) / n)
            parts.append(PS.box(f"slat{i}", s - leg * 2 - 0.05, 0.035, 0.012, m, at=(0, y, s / 2 - leg / 2 - 0.02), detail=1, group="slats"))
        seat.support = {"top": seat.support["top"]}
    elif kind == "stool":
        m = mat or "wood"; r, h, leg = P["r"], P["h"], P["leg"]
        seat = PS.cylinder("seat", r, 0.035, m, at=(0, h - 0.035, 0), n=28)
        parts.append(seat)
        for i, a in enumerate(np.linspace(0, 2 * math.pi, 3, endpoint=False) + 0.5):
            parts.append(PS.cylinder(f"leg{i}", leg / 2, h - 0.03, m, r2=leg / 2.6, at=(math.cos(a) * r * 0.7, 0, math.sin(a) * r * 0.7), n=10, group="legs"))
    elif kind == "chest":
        m = mat or "wood"; w, d, h, tk, lid = P["w"], P["d"], P["h"], P["t"], P["lid_h"]; open_deg = float(P.get("open", 0)); hb = h - lid
        parts += [PS.box("floor_b", w, tk, d, m, at=(0, 0, 0), group="body"),
                  PS.box("wall_f", w, hb - tk, tk, m, at=(0, tk, -(d / 2 - tk / 2)), group="body"),
                  PS.box("wall_b", w, hb - tk, tk, m, at=(0, tk, d / 2 - tk / 2), group="body"),
                  PS.box("wall_l", tk, hb - tk, d - 2 * tk, m, at=(-(w / 2 - tk / 2), tk, 0), group="body"),
                  PS.box("wall_r", tk, hb - tk, d - 2 * tk, m, at=(w / 2 - tk / 2, tk, 0), group="body")]
        lidp = PS.box("lid", w + 0.015, lid, d + 0.015, m, at=(0, hb, 0)); parts.append(lidp)
        hy, hz = hb, d / 2 + 0.008                                               # hinge axis along the back top edge: functional, and visible
        for sg, nm in ((-1, "hinge_l"), (1, "hinge_r")):
            h_ = PS.box(nm, 0.07, 0.008, 0.045, "iron", at=(sg * w * 0.32, hy - 0.004, hz - 0.012), detail=2); parts.append(h_)
            h_.joins = [{"a": nm, "b": "lid", "kind": "hinge"}, {"a": nm, "b": "wall_b", "kind": "hinge"}]
        hasp = PS.box("hasp", 0.05, 0.08, 0.006, "brass", at=(0, hb - 0.03, -(d / 2 + 0.005)), detail=2); parts.append(hasp)
        hasp.joins = [{"a": "hasp", "b": "wall_f", "kind": "fixed"}]
        straps = []                                                              # iron straps lie on the outside of the boards; they never pass through the hollow
        for sg, nm in ((-1, "l"), (1, "r")):
            parts.append(PS.box(f"strap_f{nm}", 0.03, hb, 0.006, "iron", at=(sg * w * 0.32, 0, -(d / 2 + 0.003)), detail=2))
            straps += [PS.box(f"strap_lt{nm}", 0.03, 0.006, d + 0.02, "iron", at=(sg * w * 0.32, h, 0), detail=2),
                       PS.box(f"strap_lf{nm}", 0.03, lid, 0.006, "iron", at=(sg * w * 0.32, hb, -(d / 2 + 0.0105)), detail=2)]
        parts += straps
        if open_deg:
            for q in [lidp] + straps: _hinged(q, (0, hy, hz), (1, 0, 0), open_deg)            # the lid swings up and back about its hinges
        lidp.joins = [{"a": "lid", "b": "hinge_l", "kind": "hinge"}, {"a": "lid", "b": "hinge_r", "kind": "hinge"}]
    elif kind == "cabinet":
        m = mat or "wood"; w, d, h, tk, n = P["w"], P["d"], P["h"], P["t"], int(P["drawers"]); opn = P.get("open") or []
        parts += [PS.box("side_l", tk, h, d, m, at=(-(w / 2 - tk / 2), 0, 0), group="shell"), PS.box("side_r", tk, h, d, m, at=(w / 2 - tk / 2, 0, 0), group="shell"),
                  PS.box("back", w - 2 * tk, h, tk, m, at=(0, 0, d / 2 - tk / 2), group="shell"), PS.box("floor_c", w - 2 * tk, tk, d, m, at=(0, 0, 0), group="shell"),
                  PS.box("top_c", w, tk, d, m, at=(0, h - tk, 0))]
        parts[-1].support = {"top": parts[-1].support["top"]}
        dh = (h - 2 * tk) / n
        for i in range(n):
            pull = float(opn[i]) if i < len(opn) else 0.0; y0 = tk + i * dh + 0.006; hh = dh - 0.012; dd = d - tk - 0.02; wd = w - 2 * tk - 0.012; zf = -(d / 2) - pull
            dp = [PS.box(f"drawer{i}_front", wd, hh, 0.018, m, at=(0, y0, zf + 0.009), group=f"drawer{i}"),
                  PS.box(f"drawer{i}_floor", wd, 0.008, dd, m, at=(0, y0 + 0.004, zf + dd / 2 + 0.018), group=f"drawer{i}", detail=1),
                  PS.box(f"drawer{i}_l", 0.012, hh - 0.012, dd, m, at=(-(wd / 2 - 0.006), y0 + 0.004, zf + dd / 2 + 0.018), group=f"drawer{i}", detail=1),
                  PS.box(f"drawer{i}_r", 0.012, hh - 0.012, dd, m, at=(wd / 2 - 0.006, y0 + 0.004, zf + dd / 2 + 0.018), group=f"drawer{i}", detail=1),
                  PS.box(f"drawer{i}_b", wd, hh - 0.012, 0.012, m, at=(0, y0 + 0.004, zf + dd + 0.012), group=f"drawer{i}", detail=1)]
            knob = PS.cylinder(f"knob{i}", 0.016, 0.022, "brass", at=(0, 0, 0), n=12, detail=2)
            knob.transform(PS.rot_x(90), np.array([0, y0 + hh / 2, zf - 0.02])); knob.joins = [{"a": f"knob{i}", "b": f"drawer{i}_front", "kind": "fixed"}]
            parts += dp + [knob]
    elif kind == "bookshelf":
        m = mat or "wood"; w, d, h, tk, n = P["w"], P["d"], P["h"], P["t"], int(P["shelves"]); rng = np.random.default_rng(int(spec.get("seed", 3)))
        parts += [PS.box("side_l", tk, h, d, m, at=(-(w / 2 - tk / 2), 0, 0), group="shell"), PS.box("side_r", tk, h, d, m, at=(w / 2 - tk / 2, 0, 0), group="shell"), PS.box("back", w - 2 * tk, h, 0.01, m, at=(0, 0, d / 2 - 0.005), group="shell")]
        sh = (h - tk) / n
        for i in range(n + 1):
            y = i * sh; sp = PS.box(f"shelf{i}", w - 2 * tk, tk, d - 0.01, m, at=(0, y, 0), group="shell", detail=0 if i in (0, n) else 1); sp.support = {"top": sp.support["top"]}; parts.append(sp)
            if i == n: break
            x = -w / 2 + tk + 0.01; k = 0
            while x < w / 2 - tk - 0.06:
                bw = float(rng.uniform(0.022, 0.05)); bh = float(rng.uniform(sh * 0.55, sh * 0.86)); bd = float(rng.uniform(d * 0.55, d * 0.8))
                parts.append(PS.box(f"book{i}_{k}", bw, bh, bd, f"book{k % 4}", at=(x + bw / 2, y + tk, -(d - bd) / 2 + 0.01), detail=2)); x += bw + 0.002; k += 1
    elif kind == "mug":
        m = mat or "clay"; r, h, wall = P["r"], P["h"], P["wall"]
        parts.append(PS.lathe("cup", [(r * 0.86, 0.0), (r, h * 0.12), (r, h)], m, hollow=wall, n=44))
        handle = PS.prism("handle", [(0.0, -h * 0.34), (h * 0.34, -h * 0.34), (h * 0.46, -h * 0.1), (h * 0.46, h * 0.1), (h * 0.34, h * 0.34), (0.0, h * 0.34), (0.0, h * 0.22), (h * 0.26, h * 0.22), (h * 0.34, h * 0.05), (h * 0.34, -h * 0.05), (h * 0.26, -h * 0.22), (0.0, -h * 0.22)], r * 0.22, m, at=(r, h * 0.5, 0), detail=1)
        handle.joins = [{"a": "handle", "b": "cup", "kind": "fixed"}]; parts.append(handle)
    elif kind == "vase":
        m = mat or "clay"; r, h, wall = P["r"], P["h"], P["wall"]
        ts = np.linspace(0, 1, 17); ctrl_t = [0.0, 0.28, 0.62, 0.82, 1.0]; ctrl_r = [0.55, 1.0, 0.72, 0.32, 0.42]         # silhouette keys, curved so the lathe reads as thrown clay
        rs = np.interp(ts, ctrl_t, ctrl_r); rs = np.convolve(np.pad(rs, 2, mode="edge"), np.ones(5) / 5, mode="valid"); parts.append(PS.lathe("body", [(float(rr) * r, float(t_) * h) for rr, t_ in zip(rs, ts)], m, hollow=wall, n=48))
    elif kind == "lantern":
        w, h = P["w"], P["h"]; m = mat or "iron"; cage = h * 0.62; b = h * 0.12
        parts.append(PS.box("base", w, b, w, m))
        for sx, sz, nm in ((-1, -1, "a"), (1, -1, "b"), (-1, 1, "c"), (1, 1, "d")):
            parts.append(PS.box(f"post_{nm}", 0.012, cage, 0.012, m, at=(sx * (w / 2 - 0.01), b, sz * (w / 2 - 0.01)), group="cage", detail=1))
        parts.append(PS.box("glass", w * 0.82, cage, w * 0.82, "glass", at=(0, b, 0)))
        cap = PS.prism("cap", [(-w / 2, 0), (w / 2, 0), (w * 0.2, h * 0.2), (-w * 0.2, h * 0.2)], w, m, at=(0, b + cage, 0)); parts.append(cap)
        rg = PS.prism("ring", PS.arch_profile(w * 0.45, w * 0.3, spring=0, thickness=0.01), 0.012, m, at=(0, b + cage + h * 0.2, 0), detail=2); rg.joins = [{"a": "ring", "b": "cap", "kind": "fixed"}]; parts.append(rg)
    elif kind == "hammer":
        L, r = P["len"], P["r"]; hd = P["head"]
        haft = PS.cylinder("haft", r, L, mat or "wood", n=12); haft.support = {}; parts.append(haft)
        head = PS.box("head", hd[0], hd[1], hd[1], "iron", at=(0, L - hd[1] * 1.3, 0)); parts.append(head)
        head.joins = [{"a": "head", "b": "haft", "kind": "wedge"}]
    elif kind in ("sword", "axe"):
        L = P["len"]; pp, _ = prop_parts("sword" if kind == "sword" else "axe")
        z = 0.0
        for pt in pp:
            ln = pt["len"] * L; hw = float(pt["width"] if not isinstance(pt["width"], list) else pt["width"][0]) * L; nm = pt["part"]; matp = {"brass": "brass", "leather_wrap": "leather", "steel": "steel", "wood_haft": "wood"}.get(pt.get("material"), "steel")
            if nm == "blade" or nm == "head":
                thick = max(hw * 0.32, 0.004)
                outline = [(-hw, 0), (hw, 0), (hw * 0.9, ln * 0.82), (0, ln), (-hw * 0.9, ln * 0.82)] if kind == "sword" else [(hw * 0.5, 0), (hw * 0.5, ln), (-hw * 1.2, ln * 0.8), (-hw * 3.4, ln * 1.15), (-hw * 4.0, ln * 0.5), (-hw * 3.4, -ln * 0.15), (-hw * 1.2, ln * 0.2)]
                b = PS.prism(nm, outline, thick, matp, at=(0, z, 0)); parts.append(b)
            elif nm == "guard":
                parts.append(PS.box(nm, hw * 2, ln, hw * 0.45, matp, at=(0, z, 0)))
            elif nm in ("pommel", "cap", "collar"):
                parts.append(PS.lathe(nm, [(hw * 0.7, 0), (hw, ln * 0.5), (hw * 0.7, ln)], matp, n=20, at=(0, z, 0), detail=1))
            else:
                parts.append(PS.cylinder(nm, hw, ln, matp, at=(0, z, 0), n=12))
            z += ln
    elif kind == "cart":
        m = mat or "wood"; w, ln, h, wr = P["w"], P["len"], P["h"], P["wheel_r"]; floor_y = wr * 1.15
        parts += [PS.box("bed", w, 0.05, ln, m, at=(0, floor_y, 0), patterns={"top": {"kind": "planks", "spacing": 0.13, "axis": "v"}})]
        for nm, x, z, wd, dp in (("side_l", -w / 2 + 0.02, 0, 0.04, ln), ("side_r", w / 2 - 0.02, 0, 0.04, ln), ("side_f", 0, -ln / 2 + 0.02, w, 0.04), ("side_b", 0, ln / 2 - 0.02, w, 0.04)):
            parts.append(PS.box(nm, wd, h - floor_y, dp, m, at=(x, floor_y + 0.05, z), group="bed"))
        for sx, sz, nm in ((-1, -0.3, "fl"), (1, -0.3, "fr"), (-1, 0.32, "bl"), (1, 0.32, "br")):
            wx, wz = sx * (w / 2 + 0.06), sz * ln
            parts += _wheel(nm, wr, (wx, wr, wz), sx)
            parts.append(PS.box(f"axle_{nm}", abs(sx * (w / 2 + 0.06)), 0.04, 0.05, m, at=(sx * (w / 4 + 0.03), wr - 0.02, wz), group="bed", detail=1))
        for sg, nm in ((-1, "shaft_l"), (1, "shaft_r")):
            s_ = PS.box(nm, 0.045, 0.045, 1.5, m, at=(sg * 0.36, floor_y - 0.02, -ln / 2 - 0.72), detail=1); parts.append(s_)
            s_.joins = [{"a": nm, "b": "bed", "kind": "bracket"}]
    elif kind == "car":
        ln, w, h, wr = P["len"], P["w"], P["h"], P["wheel_r"]
        prof = [(-ln / 2, 0.32), (ln / 2, 0.32), (ln / 2, 0.68), (ln * 0.36, 0.86), (ln * 0.15, 0.9), (ln * 0.08, h * 0.97), (-ln * 0.2, h), (-ln * 0.34, h * 0.68), (-ln / 2, h * 0.5)]
        body = PS.prism("body", prof, w, mat or "car", at=(0, 0, 0)); parts.append(body)
        cabin = [(-ln * 0.30, h * 0.72), (ln * 0.05, h * 0.72), (ln * 0.03, h * 0.93), (-ln * 0.225, h * 0.93)]   # the side glass stays inside the body's cabin profile
        for sg, nm in ((-1, "win_l"), (1, "win_r")):
            parts.append(PS.prism(nm, cabin, 0.006, "glassdark", at=(0, 0, sg * (w / 2 + 0.003)), detail=1, group="glass"))
        for sx, sz, nm in ((1, -1, "fl"), (1, 1, "fr"), (-1, -1, "bl"), (-1, 1, "br")):
            w_ = PS.cylinder(f"wheel_{nm}", wr, 0.22, "iron", at=(0, 0, 0), n=24); w_.transform(PS.rot_x(90), np.array([sx * ln * 0.31, wr, sz * (w / 2 - 0.1)])); w_.hulls = [PS.hull_of(w_.faces)]; parts.append(w_)
    return parts


def _wheel(nm, r, c, side):
    """rim + hub + spokes in a vertical wheel plane normal to X (side -1 left, +1 right); each is its own Part"""
    PS = _p3(); parts = []; x, y, z = c
    rim = PS.lathe(f"rim_{nm}", [(r, -0.03), (r, 0.03)], "wood", n=36, hollow=0.05, through=True)
    rim.transform(PS.rot_z(90), np.array([x, y, z])); rim.hulls = [PS.hull_of(rim.faces)]; parts.append(rim)
    hub = PS.cylinder(f"hub_{nm}", r * 0.18, 0.1, "iron", n=18, at=(0, -0.05, 0)); hub.transform(PS.rot_z(90), np.array([x, y, z])); hub.hulls = [PS.hull_of(hub.faces)]; parts.append(hub)
    for k in range(8):
        a = 2 * math.pi * k / 8
        s = PS.box(f"spoke_{nm}_{k}", 0.03, r * 0.82, 0.03, "wood", at=(0, r * 0.14, 0), detail=2)
        s.transform(PS.rot_x(math.degrees(a)), np.array([x, y, z])); s.hulls = [PS.hull_of(s.faces)]; parts.append(s)
    return parts


# ---------------------------------------------------------------- architecture: openings
def door_parts(pid, cx, width, height, thick_wall, leaf_t, open_deg=0.0, hinge="left", zb=0.0, y0=0.0, material="wood", casing=0.08, arch=False):
    """a door in a wall opening, local wall frame (wall along X, front face toward -z, back face at z=zb): leaf hinged at the jamb, panels, knob, hinge barrels, casing.
    open_deg swings the leaf away from the viewer about its hinge line."""
    PS = _p3(); parts = []; xl, xr = cx - width / 2, cx + width / 2; zf = zb - thick_wall
    leaf = PS.box(f"{pid}.leaf", width - 0.01, height - 0.01, leaf_t, material, at=(cx, y0 + 0.005, zb - leaf_t / 2))
    leaf.support = {}
    panels = []
    for i, (yb, yt) in enumerate(((0.12, 0.42), (0.55, 0.92))):
        p = PS.box(f"{pid}.panel{i}", width * 0.68, (yt - yb) * height, 0.008, material, at=(cx, y0 + yb * height, zb - leaf_t - 0.004), detail=1, group="panels")
        p.joins = [{"a": p.id, "b": leaf.id, "kind": "fixed"}]; panels.append(p)
    hx = xl if hinge == "left" else xr; kx = xr - 0.09 if hinge == "left" else xl + 0.09
    knob = PS.cylinder(f"{pid}.knob", 0.024, 0.05, "brass", n=14, detail=2); knob.transform(PS.rot_x(90), np.array([kx, y0 + height * 0.47, zb - leaf_t - 0.03])); knob.hulls = [PS.hull_of(knob.faces)]
    knob.joins = [{"a": knob.id, "b": leaf.id, "kind": "fixed"}]
    hinges = []
    for i, h_ in enumerate((0.1, 0.88)):
        hg = PS.cylinder(f"{pid}.hinge{i}", 0.012, 0.08, "iron", n=10, at=(hx, y0 + h_ * height - 0.04, zb - leaf_t), detail=2); hg.joins = [{"a": hg.id, "b": leaf.id, "kind": "hinge"}]; hinges.append(hg)
    moving = [leaf] + panels + [knob]
    if open_deg:
        for p in moving: _hinged(p, (hx, y0, zb), (0, 1, 0), open_deg * (-1 if hinge == "left" else 1))
    parts += moving + hinges
    if casing and not arch:
        for nm, x, wd, ht, yy in (("case_l", xl - casing / 2, casing, height + casing, y0), ("case_r", xr + casing / 2, casing, height + casing, y0), ("case_t", cx, width, casing, y0 + height)):
            parts.append(PS.box(f"{pid}.{nm}", wd, ht, 0.025, material, at=(x, yy, zf - 0.0125), detail=1, group="casing"))
    elif casing:
        ring = PS.prism(f"{pid}.arch", PS.arch_profile(width, height, thickness=casing), 0.03, "stone", at=(cx, y0, zf - 0.015), detail=1); parts.append(ring)
    return parts


def window_parts(pid, cx, width, height, sill, thick_wall, zb=0.0, y0=0.0, frame=0.05, muntin=0.018, shutters=None, material="wood", wall_id=None, pane="glass"):
    """window in its opening: frame, sash cross, pane, projecting sill; shutters optional (hinged boards standing open)"""
    PS = _p3(); parts = []; xl = cx - width / 2; xr = cx + width / 2; yb = y0 + sill; zf = zb - thick_wall
    z = zb - 0.03
    for nm, x, wd, h_, yy in (("frame_l", xl + frame / 2, frame, height, yb), ("frame_r", xr - frame / 2, frame, height, yb), ("frame_t", cx, width, frame, yb + height - frame), ("frame_b", cx, width, frame, yb)):
        parts.append(PS.box(f"{pid}.{nm}", wd, h_, 0.04, material, at=(x, yy, z), group="frame"))
    parts.append(PS.box(f"{pid}.pane", width - 2 * frame, height - 2 * frame, 0.005, pane, at=(cx, yb + frame, z), detail=0))
    parts.append(PS.box(f"{pid}.mull_v", muntin, height - 2 * frame, 0.022, material, at=(cx, yb + frame, z - 0.012), detail=1, group="sash"))
    parts.append(PS.box(f"{pid}.mull_h", width - 2 * frame, muntin, 0.022, material, at=(cx, yb + height / 2, z - 0.012), detail=1, group="sash"))
    parts.append(PS.box(f"{pid}.sill", width + 0.1, 0.04, thick_wall * 0.6 + 0.06, "stone", at=(cx, yb - 0.04, zf - 0.03), detail=1))
    if shutters:
        for sg, nm, hx in ((-1, "shutter_l", xl), (1, "shutter_r", xr)):
            s = PS.box(f"{pid}.{nm}", width * 0.5, height, 0.025, material, at=(hx + sg * -width * 0.25, yb, zf - 0.03), patterns={"front": {"kind": "planks", "spacing": 0.07, "axis": "v"}}, detail=1)
            _hinged(s, (hx, yb, zf - 0.02), (0, 1, 0), -sg * 110 * (shutters if isinstance(shutters, (int, float)) and not isinstance(shutters, bool) else 1))
            s.joins = [{"a": s.id, "b": wall_id or f"{pid}.frame_{'l' if sg < 0 else 'r'}", "kind": "hinge"}]; parts.append(s)
    return parts


def _wall_openings(pid, length, h, t, ops, material, at, pattern, xf=None, pane="glass"):
    """a wall part + its door/window parts in the wall's local frame, optionally moved by xf=(R,t) to its place in the room"""
    PS = _p3(); wall = PS.wall_with_openings(pid, length, h, t, ops, material=material, at=at, pattern=pattern)
    x0, y0, z0 = at; parts = [wall]; lx = x0 - length / 2; zb = z0 + t / 2
    Pp = T("props")["prop3d"]
    for k, o in enumerate(ops):
        cx = lx + float(o["x"]); oid = o.get("id", f"{pid}_{o['kind']}{k}"); arch = o.get("shape") == "arch"
        if o["kind"] == "door":
            parts += door_parts(oid, cx, float(o["w"]), float(o["h"]), t, Pp["door"]["leaf_t"], float(o.get("open", 0)), o.get("hinge", "left"), zb=zb, y0=y0 + float(o.get("sill", 0)), material=o.get("material", "wood"), casing=Pp["door"]["casing"], arch=arch)
        elif o["kind"] == "window":
            parts += window_parts(oid, cx, float(o["w"]), float(o["h"]), float(o.get("sill", 0.9)), t, zb=zb, y0=y0, frame=Pp["window"]["frame"], muntin=Pp["window"]["muntin"], shutters=o.get("shutters"), material=o.get("material", "wood"), wall_id=pid, pane=o.get("pane", pane))
        elif o["kind"] == "arch":
            ring = PS.prism(f"{oid}.arch", PS.arch_profile(float(o["w"]), float(o["h"]), thickness=0.1), t + 0.04, "stone", at=(cx, y0, z0), detail=1); parts.append(ring)
    if xf is not None:
        for p in parts: p.transform(xf[0], xf[1])
    return parts


def build_room3d(spec):
    """{"w","d","h","thick","walls":{"back":{"openings":[...]},"left":{...},"right":{...},"front":{...}},"floor":PATTERN,"wall_pattern":PATTERN,"ceiling":true,"stairs":{...}}
    -> [Part]. x -w/2..w/2, z 0..d (z=d back wall), floor top at y=0. Walls are real boxes with the given thickness; opening x is measured from each wall's left end as seen from inside."""
    PS = _p3(); w, d, h = float(spec["w"]), float(spec["d"]), float(spec.get("h", 2.8)); t = float(spec.get("thick", 0.18)); parts = []
    fp = spec.get("floor", {"kind": "planks", "spacing": 0.18, "axis": "v"}); wm = spec.get("wall_material", "plaster"); wp = spec.get("wall_pattern")
    floor = PS.box("floor", w + 2 * t, t, d + 2 * t, spec.get("floor_material", "wood"), at=(0, -t, d / 2), patterns={"top": fp}); floor.faces[4].name = "top"
    floor.support = {"top": floor.support["top"]}; parts.append(floor)
    if spec.get("ceiling", True):
        c = PS.box("ceiling", w + 2 * t, t, d + 2 * t, "plaster", at=(0, h, d / 2)); c.support = {}; parts.append(c)
    walls = spec.get("walls", {})
    def ops_of(n): return [dict(o, id=o.get("id", f"{n}_{o['kind']}{i}")) for i, o in enumerate((walls.get(n) or {}).get("openings", []))]
    if walls.get("back", {}) is not False: parts += _wall_openings("wall_back", w + 2 * t, h, t, ops_of("back"), wm, (0, 0, d + t / 2), wp)
    if walls.get("left", {}) is not False: parts += _wall_openings("wall_left", d, h, t, ops_of("left"), wm, (0, 0, 0), wp, xf=(PS.rot_y(-90), np.array([-w / 2 - t / 2, 0, d / 2])))
    if walls.get("right", {}) is not False: parts += _wall_openings("wall_right", d, h, t, ops_of("right"), wm, (0, 0, 0), wp, xf=(PS.rot_y(90), np.array([w / 2 + t / 2, 0, d / 2])))
    if walls.get("front"): parts += _wall_openings("wall_front", w + 2 * t, h, t, ops_of("front"), wm, (0, 0, 0), wp, xf=(PS.rot_y(180), np.array([0, 0, -t / 2])))
    if spec.get("baseboard", True):
        bh = 0.12
        parts.append(PS.box("base_back", w, bh, 0.02, "wood", at=(0, 0, d - 0.01), detail=1, group="baseboard"))
        parts.append(PS.box("base_left", 0.02, bh, d, "wood", at=(-w / 2 + 0.01, 0, d / 2), detail=1, group="baseboard"))
        parts.append(PS.box("base_right", 0.02, bh, d, "wood", at=(w / 2 - 0.01, 0, d / 2), detail=1, group="baseboard"))
    for k, b in enumerate(spec.get("beams", [])):
        parts.append(PS.box(f"beam{k}", w, 0.2, 0.22, "wood", at=(0, h - 0.2, float(b)), detail=1, group="beams"))
    st_ = spec.get("stairs")
    if st_:
        S = T("props")["prop3d"]["stairs"]; rise = float(st_.get("rise", S["rise"])); run = float(st_.get("run", S["run"])); n = int(st_.get("n", 10)); sw = float(st_.get("w", 1.0))
        steps = PS.stairs("stairs", sw, rise, run, n, st_.get("material", "wood"), group="stairs")
        R = PS.rot_y(float(st_.get("rot", 0))); at = np.array([float(st_["at"][0]), 0.0, float(st_["at"][1])])
        for p in steps: p.transform(R, at)
        parts += steps
    return parts


def build_building3d(spec):
    """{"w","d","h","wall_material","wall_pattern","thick","front":{"openings":[...]},"right":{...},"left":{...},"roof":{"pitch":deg,"overhang":m,"material","pattern"},"chimney":{x,z,w,h},"steps":{...},"bays":{"n","windows"...}}
    -> [Part] footprint x -w/2..w/2, z 0..d with front wall at z=0; walls stand on y=0; gable roof with ridge along X."""
    PS = _p3(); w, d, h = float(spec["w"]), float(spec["d"]), float(spec["h"]); t = float(spec.get("thick", 0.3)); wm = spec.get("wall_material", "brick"); wp = spec.get("wall_pattern", {"kind": "bricks", "spacing": 0.3, "height": 0.09, "width": 0.3, "min_gap": 3.0})
    parts = []
    fronts = spec.get("front", {}); ops = list(fronts.get("openings", []))
    bays = spec.get("bays")
    if bays:   # measured divisions: equal bay width, door in the marked bay, windows in the others
        n = int(bays["n"]); bw = w / n; door_bay = bays.get("door", n // 2)
        for i in range(n):
            cx = bw * (i + 0.5)
            if i == door_bay: ops.append({"kind": "door", "id": f"door_{i}", "x": cx, "w": 1.05, "h": 2.2, "shape": bays.get("door_shape", "rect"), "open": bays.get("door_open", 0), "sill": float((spec.get("steps") or {}).get("n", 0)) * float((spec.get("steps") or {}).get("rise", 0.16))})
            else:
                ops.append({"kind": "window", "id": f"win_{i}", "x": cx, "w": min(bw * 0.5, 1.15), "h": 1.35, "sill": 0.95, "shutters": bays.get("shutters")})
                if bays.get("upper"): ops.append({"kind": "window", "id": f"win_up_{i}", "x": cx, "w": min(bw * 0.5, 1.15), "h": 1.2, "sill": float(bays["upper"]), "shutters": bays.get("shutters")})
    parts += _wall_openings("wall_front", w, h, t, ops, wm, (0, 0, t / 2), wp, None, pane="glassdark")
    bk = spec.get("back", {}); parts += _wall_openings("wall_back", w, h, t, list(bk.get("openings", [])), wm, (0, 0, d - t / 2), wp, xf=None)
    def side(nm, xpos, deg, conf):
        return _wall_openings(nm, d - 2 * t, h, t, list(conf.get("openings", [])), wm, (0, 0, 0), wp, xf=(PS.rot_y(deg), np.array([xpos, 0, d / 2])), pane="glassdark")
    parts += side("wall_left", -w / 2 + t / 2, 90, spec.get("left", {})) + side("wall_right", w / 2 - t / 2, -90, spec.get("right", {}))
    r = spec.get("roof", {}); pitch = float(r.get("pitch", 40)); ov = float(r.get("overhang", 0.35)); rm = r.get("material", "shingle")
    pr = math.radians(pitch); rt = float(r.get("thick", 0.12)); slope = (d / 2 + ov) / math.cos(pr); rw = w + 2 * ov
    pat = r.get("pattern", {"kind": "shingles", "spacing": 0.26, "height": 0.16, "width": 0.26, "min_gap": 3.0})
    Rs_ = PS.rot_x(-pitch); ts_ = np.array([0.0, h - ov * math.tan(pr), -ov])
    slab_f = PS.box("roof_f", rw, rt, slope, rm, at=(0, 0, slope / 2), patterns={"top": pat}); slab_f.support = {}; slab_f.transform(Rs_, ts_)
    slab_f.joins = [{"a": "roof_f", "b": "wall_front", "kind": "fixed"}]
    slab_b = PS.box("roof_b", rw, rt, slope, rm, at=(0, 0, slope / 2), patterns={"top": pat}); slab_b.support = {}; slab_b.transform(Rs_, ts_)
    slab_b.transform(PS.rot_y(180), np.array([0.0, 0.0, d]))
    parts += [slab_f, slab_b]
    y0 = h
    gable_h = (d / 2) * math.tan(math.radians(pitch))
    for sg, nm in ((-1, "gable_l"), (1, "gable_r")):
        gab = PS.prism(nm, [(-d / 2, y0), (d / 2, y0), (0, y0 + gable_h - 0.05)], t, wm, end_pattern=wp); gab.transform(PS.rot_y(90), np.array([sg * (w / 2 - t / 2), 0, d / 2])); gab.hulls = [PS.hull_of(gab.faces)]; parts.append(gab)
    c = spec.get("chimney")
    if c:
        ch = PS.box("chimney", float(c.get("w", 0.55)), float(c.get("h", (d / 2) * math.tan(pr) + 1.0)), float(c.get("d", 0.55)), "brick", at=(float(c.get("x", w * 0.3)), y0 + float(c.get("y", 0.2)), float(c.get("z", d * 0.32))), patterns={"front": {"kind": "bricks", "spacing": 0.22, "height": 0.08, "width": 0.22}})
        parts.append(ch)
    st_ = spec.get("steps")
    if st_:
        ss = PS.stairs("steps", float(st_.get("w", 1.6)), float(st_.get("rise", 0.16)), float(st_.get("run", 0.3)), int(st_.get("n", 3)), st_.get("material", "stone"))
        n_ = int(st_.get("n", 3)); run_ = float(st_.get("run", 0.3))
        ts = np.array([float(st_.get("x", 0.0)), 0.0, -n_ * run_ - 0.002])     # the flight climbs toward +z, up to the door in the front wall
        for p in ss: p.transform(np.eye(3), ts)
        parts += ss
    return parts
