"""Construction templates (the books' method as data): construct_head / construct_body ops, `look construction` and
`check --construction`.

Templates are JSON files in easel/templates/ (one per template). Every number carries provenance
{"value", "spread", "n", "source": "measured"|"estimated", "cites"}; ops use the value and record which estimated
values a drawing relied on, so `check --construction` can report them. The head/body files are PLACEHOLDERS from our
own-words notes until the measured specs land in _research/How-to-draw-books/TEMPLATES/.

Landmark comparison uses `_tools/measure` (its `compare`) when that package exists, so drawings and templates are judged
with the same ruler; until then a minimal local fallback is used and reported as such.
"""
import glob, json, math, os
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from core import pen, BadOp

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(HERE, "templates")
COL = {"head": "#3d8fd6", "box": "#d98c3d", "robot": "#c0392b", "masses": "#8e44ad", "landmarks": "#16a085"}


# ===================================================================== templates
def load_templates():
    out = {}
    for f in sorted(glob.glob(os.path.join(TEMPLATE_DIR, "*.json"))):
        t = json.load(open(f)); out[t["id"]] = t
    return out


def V(entry, used=None, key=""):
    """value of a provenance entry; records estimated values the caller relied on"""
    if entry is None: return None
    if not isinstance(entry, dict): return entry
    if used is not None and entry.get("source") != "measured":
        used[key] = {"value": entry["value"], "source": entry.get("source", "estimated"), "cites": entry.get("cites", [])}
    return entry["value"]


def compare(measured, template, scale):
    """landmark error per name, normalised by `scale` (head height). Uses _tools/measure's compare when present."""
    try:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "measure"))
        import measure  # noqa: F401
        if hasattr(measure, "compare"):
            return measure.compare(measured, template, scale), "measure.compare"
    except ImportError:
        pass
    err = {k: float(np.hypot(*(np.asarray(measured[k]) - np.asarray(template[k])))) / scale for k in measured if k in template}
    return err, "fallback (no _tools/measure yet)"


# ===================================================================== head
JAW_MAP = {"anime_v": "anime", "square_soft": "square", "egg": "egg", "round": "round", "square": "square", "v": "v", "anime": "anime"}


def ratio_system(kind, spec, used=None):
    """golden / silver: which divisions they set (data in the template's `ratio_systems`). Defaults are the divisions the
    measured book data support; anything else is opt-in (`divisions`) and recorded as UNSUPPORTED."""
    T = load_templates()[kind]; name = spec.get("ratio_system", "measured") or "measured"
    rs = T.get("ratio_systems", {})
    if name not in rs: raise BadOp(f"unknown ratio_system '{name}'", f"one of {', '.join(rs) or 'measured'}")
    R = rs[name]; sets = dict(R.get("default", {}))
    for d in spec.get("divisions", []) or []:
        if d not in R.get("optional", {}): raise BadOp(f"ratio_system {name} has no division '{d}'", f"optional: {', '.join(R.get('optional', {}))}")
        sets[d] = R["optional"][d]
    if used is not None:
        for d, info in sets.items():
            used[f"ratio.{name}.{d}"] = {"value": info["sets"], "source": {True: "supported", "weak": "weak"}.get(info.get("supported"), "unsupported"),
                                         "cites": [info.get("evidence", "")]}
    return name, sets, R


def head_geometry(spec, used=None):
    """template lines on the unit head (crown y=-1, chin y=1, width x -1..1, x unit = half the skull width W)"""
    T = load_templates()["head"]; style = spec.get("style", "anime")
    ty = T["types"].get(spec.get("type", "heroine"), {})
    style = ty.get("style", style) if spec.get("type") not in (None, "heroine") else style
    style = T.get("aliases", {}).get(style, style)
    if style not in T["styles"]: raise BadOp(f"no head template style '{style}'", f"styles: {', '.join(T['styles'])} (+ aliases {', '.join(T.get('aliases', {}))})")
    S = T["styles"][style]
    g = lambda k, d=None: V(S.get(k), used, f"head.{style}.{k}") if S.get(k) is not None else d
    wh = g("WH"); eye_y = g("eye_y"); eye_w = g("eye_w"); gap = g("eye_gap"); aspect = g("eye_aspect")
    brow_y, nose_y = g("brow_y"), g("nose_y")
    mc = S.get("mouth_in_nose_chin")   # a per-book range: `book: "M2"` picks that book's value instead of the A/B default
    if mc is not None:
        frac_ = (mc.get("by_book") or {}).get(spec.get("book") or "", {}).get("value", V(mc, used, f"head.{style}.mouth_in_nose_chin"))
        mouth_y = nose_y + (1 - nose_y) * frac_
    else: mouth_y = g("mouth_y")
    name, sets, R = ratio_system("head", spec, used)
    target = R.get("phi") or R.get("ratio")
    if "head_hw" in sets: wh = 1.0 / target
    if "eye_line" in sets: eye_y = target / (1 + target)
    if "mouth_line" in sets: mouth_y = nose_y + (1 - nose_y) * (1 / (1 + target))
    if spec.get("head_scale"): pass   # (applied to h by construct_head)
    return {"style": style, "wh": wh, "eye_y": eye_y, "brow_y": brow_y, "nose_y": nose_y, "mouth_y": mouth_y, "eye_w": eye_w,
            "eye_x": eye_w * (1 + gap), "eye_hh": eye_w * wh * aspect, "mouth_w": g("mouth_w"), "hairline": g("hairline_y", 0.2),
            "ear_top": g("ear_top_y", brow_y), "ear_bot": g("ear_bot_y", nose_y), "tilt": g("eye_tilt", 0.0),
            "jaw": JAW_MAP.get(S.get("jaw", "v"), "v"), "nose": S.get("nose", "tick"), "ratio_system": name, "divisions": sorted(sets)}


def _proj(spec):
    import figure as FG
    c = np.asarray(spec["at"], float); h = float(spec["h"]); R = (spec.get("wh", 0.78) / 2 * h, 0.5 * h)
    yaw, pitch, roll = float(spec.get("turn", 0)), float(spec.get("tilt", 0)), float(spec.get("roll", 0))
    def surf(x, y): return (x, y, math.sqrt(max(0.0, 1 - x * x - (y * 0.85) ** 2)) * 0.95)
    P = lambda x, y, z: FG.project((x, y, z), c, R, yaw, pitch, roll)[0]
    S = lambda x, y: P(*surf(x, y))
    return P, S, R


def construct_head(spec, used=None):
    """-> (guide pieces [(geom, colour, opacity)], anchors {name: (x, y)}, geom for the face op)"""
    import figure as FG
    G = head_geometry(spec, used); spec["wh"] = G["wh"]; P, S, R = _proj(spec); h = float(spec["h"]); w = 0.35 * max(0.5, h / 40)
    ey, by, ny, my = (G[k] * 2 - 1 for k in ("eye_y", "brow_y", "nose_y", "mouth_y")); hl = G["hairline"] * 2 - 1
    et, eb = G["ear_top"] * 2 - 1, G["ear_bot"] * 2 - 1
    pieces = []; A = {}
    line = lambda pts, wt=w, op=0.9: pieces.append((LineString(pts).buffer(wt / 2), COL["head"], op))
    # 1 cranium sphere + jaw (the book's egg + chin)
    cc = P(0, -0.22, 0); pieces.append((Point(cc).buffer(R[0]).exterior.buffer(w / 2), COL["head"], 0.6))
    ring = FG.head_ring(G["jaw"]); outline = [P(x, y, math.sqrt(max(0, 1 - x * x - y * y)) * 0.3) for x, y in ring]
    line(outline + outline[:1], w, 0.9)
    # 2 centre line following the turn + the horizontal guide lines wrapping the form
    line([S(0, y) for y in np.linspace(-0.95, 0.98, 24)])
    for nm, y, span in (("brow", by, 0.9), ("eye", ey, 0.95), ("nose", ny, 0.7), ("mouth", my, 0.6), ("hairline", hl, 0.85)):
        line([S(x, y) for x in np.linspace(-span, span, 24)], w * (1.4 if nm == "eye" else 1.0), 0.75)
        A[f"{nm}_c" if nm != "hairline" else "hairline"] = S(0, y)
    # 3 eye boxes (width / spacing rule), brow points
    hw, hh, ex = G["eye_w"], G["eye_hh"], G["eye_x"]
    for side, nm in ((-1, "l"), (1, "r")):
        x0 = side * ex; inner, outer = x0 - side * hw, x0 + side * hw
        box = [S(inner, ey - hh), S(outer, ey - hh), S(outer, ey + hh), S(inner, ey + hh)]
        line(box + box[:1], w, 0.8)
        A.update({f"eye_{nm}": S(x0, ey), f"eye_{nm}.inner": S(inner, ey), f"eye_{nm}.outer": S(outer, ey),
                  f"eye_{nm}.top": S(x0, ey - hh), f"eye_{nm}.bottom": S(x0, ey + hh), f"brow_{nm}": S(x0, by)})
        # cheekbone V: outer eye corner -> mouth corner -> chin point
        line([S(outer, ey + hh * 0.6), S(side * G["mouth_w"], my), P(0, 1.0, 0.0)], w * 0.8, 0.6)
        A[f"mouth_{nm}"] = S(side * G["mouth_w"], my); A[f"cheek_{nm}"] = S(outer, ey + hh * 0.6)
        # ear band (brow -> nose), just behind the centre of the side of the head
        e_top, z1 = FG.project((side * 0.97, et, 0.05), np.asarray(spec["at"], float), R, float(spec.get("turn", 0)), float(spec.get("tilt", 0)), float(spec.get("roll", 0)))
        e_bot, z2 = FG.project((side * 0.97, eb, 0.05), np.asarray(spec["at"], float), R, float(spec.get("turn", 0)), float(spec.get("tilt", 0)), float(spec.get("roll", 0)))
        if z1 > -0.15:
            line([e_top, e_bot], w * 2.2, 0.45); A[f"ear_{nm}.top"] = e_top; A[f"ear_{nm}.bottom"] = e_bot
        jy = min(0.92, my + 0.05); A[f"jaw_{nm}"] = P(side * FG.jaw_half_width(G["jaw"], jy), jy, 0.2)
        # neck attach (thin for a heroine): from under the jaw hinge down past the chin
        nx = side * 0.26
        line([P(nx, 0.55, -0.1), P(nx * 0.95, 1.45, -0.1)], w, 0.55); A[f"neck_{nm}"] = P(nx, 1.1, -0.1)
    A.update({"crown": P(0, -1.0, 0.0), "chin": P(0, 1.0, 0.0), "nose_tip": S(0, ny), "mouth_c": S(0, my), "centre": tuple(spec["at"]),
              "cranium": cc})
    geom = {"eye_y": G["eye_y"], "eye_w": G["eye_w"], "eye_x": G["eye_x"], "eye_hh": G["eye_hh"], "brow_y": G["brow_y"],
            "nose_y": G["nose_y"], "mouth_y": G["mouth_y"], "mouth_w": G["mouth_w"], "jaw": G["jaw"], "wh": G["wh"], "tilt": G["tilt"]}
    return pieces, {k: (float(v[0]), float(v[1])) for k, v in A.items()}, geom


def head_point(st, ref, uv):
    """a point given on a constructed head's unit surface: {"head": "kai", "uv": [x, y]} (x -1..1, y crown -1..chin 1)"""
    c = getattr(st, "constructs", {}).get(f"head.{ref}")
    if c is None: raise BadOp(f"no construct_head '{ref}'", "run construct_head first")
    _, S, _ = _proj(c["spec"]); return S(float(uv[0]), float(uv[1]))


def measure_face(out, spec):
    """landmarks measured from the DRAWN face shapes/lines (what the check compares with the template)"""
    S_ = out["shapes"]; L_ = out["lines"]; m = {}
    roll = math.radians(float(spec.get("roll", 0))); ud = np.array([math.cos(roll), math.sin(roll)])
    yaw = float(spec.get("yaw", 0)); far = ("l" if yaw < 0 else "r") if abs(yaw) >= 20 else None
    for nm in ("l", "r"):
        e = S_.get(f"eye_white_{nm}")
        if e is not None and not e.is_empty:   # the eye's corners = its extreme points across the face; centre = their midpoint
            pts = np.asarray(e.exterior.coords if e.geom_type == "Polygon" else max(e.geoms, key=lambda g: g.area).exterior.coords)
            pr = pts @ ud; a, b = pts[np.argmin(pr)], pts[np.argmax(pr)]
            cl_ = out["lines"].get("centre_line"); c0 = (np.asarray(cl_, float).mean(0) if cl_ else np.asarray(spec["at"], float)) @ ud
            if abs(yaw) < 60: m[f"eye_{nm}.inner"] = tuple(a if abs(pr.min() - c0) < abs(pr.max() - c0) else b)   # (profile: no inner corner)
            if not (nm == far and e.buffer(0.05 * float(spec["hu"])).difference(S_["head"]).area > 0):
                m[f"eye_{nm}"] = tuple((a + b) / 2)   # (a far eye turned behind the face edge keeps only its inner corner)
    if far and all(f"eye_white_{n_}" in S_ and not S_[f"eye_white_{n_}"].is_empty for n_ in "lr"):
        def w_(g_): q_ = np.asarray(g_.convex_hull.exterior.coords) @ ud; return float(q_.max() - q_.min())
        near_ = "r" if far == "l" else "l"; m["far_near"] = (w_(S_[f"eye_white_{far}"]) / max(1e-6, w_(S_[f"eye_white_{near_}"])), 0.0)
    if "nose" in L_: m["nose_tip"] = tuple(L_["nose"][-1]) if spec.get("style") != "anime" else tuple(out["anchors"]["nose"])
    if "mouth" in L_:
        mm = np.asarray(L_["mouth"]); m["mouth_c"] = tuple(mm.mean(0))
    hd = S_["head"]; c = np.asarray(spec["at"], float)
    roll = math.radians(float(spec.get("roll", 0))); vd = np.array([-math.sin(roll), math.cos(roll)])
    pts = np.asarray(hd.exterior.coords); m["chin"] = tuple(pts[np.argmax((pts - c) @ vd)])
    return {k: (float(v[0]), float(v[1])) for k, v in m.items()}


# ===================================================================== body
def body_measure(F):
    """pose-independent proportions from the doll (foreshortening undone)"""
    J = {k: np.asarray(v, float) for k, v in F["joints"].items()}; meta = F["meta"]; hu = meta["hu"]; fs = meta.get("foreshorten") or {}
    d = lambda a, b, f=1.0: float(np.hypot(*(J[b] - J[a]))) / f
    head = d("crown", "chin"); neck = d("chin", "neck"); chest = d("neck", "waist"); abd = d("waist", "pelvis")
    thigh = (d("hip_n", "kn_n", fs.get("thigh_n", 1)) + d("hip_f", "kn_f", fs.get("thigh_f", 1))) / 2
    shin = (d("kn_n", "an_n", fs.get("calf_n", 1)) + d("kn_f", "an_f", fs.get("calf_f", 1))) / 2
    sole = 0.12 * hu; crotch_drop = 0.3 * hu
    chest_u = (J["neck"] - J["waist"]) / (np.hypot(*(J["neck"] - J["waist"])) or 1)
    sh_drop = float(np.mean([(J["neck"] - J[k]) @ chest_u for k in ("sh_n", "sh_f")]))     # how far the shoulder line sits below the neck pit
    total = head + neck + chest + abd + thigh + shin + sole
    ua_n, ua_f = d("sh_n", "el_n", fs.get("upper_arm_n", 1)), d("sh_f", "el_f", fs.get("upper_arm_f", 1))
    sh_to_waist = chest - sh_drop
    fa = (d("el_n", "wr_n", fs.get("forearm_n", 1)) + d("el_f", "wr_f", fs.get("forearm_f", 1))) / 2
    return {"heads": total / hu, "crotch_frac": (head + neck + chest + abd + crotch_drop) / total, "knee_in_leg": thigh / (thigh + shin + sole),
            "elbow_at_waist": ((ua_n + ua_f) / 2) / max(1e-6, sh_to_waist), "arm_equal": abs(ua_n - ua_f) / max(ua_n, ua_f),
            "chest_bottom_frac": (head + neck + chest * 0.72) / total, "hu": hu, "total": total,
            "shoulder_line": (head + neck + sh_drop) / hu, "forearm_to_upper_arm": fa / max(1e-6, (ua_n + ua_f) / 2)}


def construct_body(F, spec, used=None):
    """box man -> robot -> masses -> landmarks, from the doll; -> ({step: pieces}, anchors)"""
    import figure as FG
    T = load_templates()["body"]; style = spec.get("style") or ("anime" if F["meta"]["style"] == "anime" else "realistic" if F["meta"]["style"] == "real" else F["meta"]["style"])
    style = T.get("aliases", {}).get(style, style)
    if style not in T["styles"]: style = "anime"
    J = {k: np.asarray(v, float) for k, v in F["joints"].items()}; meta = F["meta"]; hu = meta["hu"]; bd = FG.BUILDS[meta["build"]]
    bt = T["builds"].get("heroine" if "hero" not in meta["build"] or "heroine" in meta["build"] else "hero_m", T["builds"]["heroine"])
    w = 0.35 * max(0.5, hu / 30); steps = {s: [] for s in T["steps"]}; A = {}
    def box(a, b, half_w, col):
        a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; n = np.array([-d[1], d[0]]) / (np.hypot(*d) or 1)
        q = [a + n * half_w, b + n * half_w, b - n * half_w, a - n * half_w]
        return (LineString([tuple(p) for p in q + q[:1]]).buffer(w / 2), col, 0.85)
    # 1 box man: chest box, waist block, pelvis box; limb boxes
    chest_bot = J["neck"] + (J["waist"] - J["neck"]) * 0.72
    steps["box"] += [box(J["neck"], chest_bot, bd["rib"] * hu, COL["box"]), box(chest_bot, J["waist"] + (J["pelvis"] - J["waist"]) * 0.3, bd["waist"] * hu * 1.1, COL["box"]),
                     box(J["waist"] + (J["pelvis"] - J["waist"]) * 0.3, J["pelvis"] + (J["pelvis"] - J["waist"]) * 0.9, bd["hip"] * hu, COL["box"])]
    for b_, a_, c_ in meta["bones"]:
        if b_ in ("abdomen", "chest", "neck", "head"): continue
        steps["box"].append(box(J[a_], J[c_], 0.18 * hu * bd["limb"] * (1.6 if "thigh" in b_ else 1.0), COL["box"]))
    # 2 robot: joint balls + bone sticks
    for j in ("sh_n", "sh_f", "el_n", "el_f", "wr_n", "wr_f", "hip_n", "hip_f", "kn_n", "kn_f", "an_n", "an_f", "neck", "waist", "pelvis"):
        r = (0.28 if j[:2] in ("sh", "hi") else 0.17) * hu * bd["limb"]
        steps["robot"].append((Point(J[j]).buffer(r).exterior.buffer(w / 2), COL["robot"], 0.9))
    for b_, a_, c_ in meta["bones"]:
        steps["robot"].append((LineString([tuple(J[a_]), tuple(J[c_])]).buffer(w * 0.7), COL["robot"], 0.8))
    # 3 masses: rib + pelvis eggs with cross-section curves, limb masses with the asymmetric profiles
    tor = FG.torso_polygon({k: tuple(v) for k, v in J.items()}, meta, bd)
    steps["masses"].append((tor.exterior.buffer(w / 2), COL["masses"], 0.8))
    eye_level = spec.get("eye_level_y") if spec.get("eye_level_y") is not None else J["crown"][1]
    for p_, half in ((chest_bot, bd["rib"] * hu), (J["waist"], bd["waist"] * hu), (J["pelvis"], bd["hip"] * hu)):
        bow = 1 if p_[1] > eye_level else -1   # below the eye level the cross-section bows down toward us (we see its top)
        t = np.linspace(0, math.pi, 20); xs = p_[0] + half * np.cos(t)[::-1] * -1; ys = p_[1] + bow * half * 0.22 * np.sin(t)
        steps["masses"].append((LineString(np.c_[xs, ys]).buffer(w * 0.4), COL["masses"], 0.75))
    for b_, a_, c_ in meta["bones"]:
        kind = b_.rsplit("_", 1)[0]
        if kind not in ("upper_arm", "forearm", "thigh", "calf"): continue
        med = J["pelvis"] if kind in ("thigh", "calf") else (J["neck"] + J["waist"]) / 2
        g, _, _ = FG.limb_polygon(J[a_], J[c_], kind, hu, med, 0.0, bd["limb"] * (bd.get("arm", 1.0) if "arm" in kind else 1.0))
        steps["masses"].append((g.exterior.buffer(w * 0.4), COL["masses"], 0.75))
    # 4 landmarks (named anchors); l/r = viewer left/right
    def lr(n_, f_):
        return (n_, f_) if J[n_][0] <= J[f_][0] else (f_, n_)
    chest_n = np.asarray(FG._u(meta["angles"]["chest"] + 90))
    rise = V(bt["clavicle_rise"], used, "body.clavicle_rise") * hu
    L_ = {"neck_pit": J["neck"], "chest_bottom": chest_bot, "waist_c": J["waist"], "navel": J["waist"] + (J["pelvis"] - J["waist"]) * 0.25,
          "crotch": J["pelvis"] + (J["pelvis"] - J["waist"]) / (np.hypot(*(J["pelvis"] - J["waist"])) or 1) * 0.3 * hu, "head_c": J["head_c"], "chin": J["chin"]}
    for pre, (a, b) in (("shoulder", lr("sh_n", "sh_f")), ("elbow", lr("el_n", "el_f")), ("wrist", lr("wr_n", "wr_f")), ("hip", lr("hip_n", "hip_f")),
                        ("knee", lr("kn_n", "kn_f")), ("ankle", lr("an_n", "an_f"))):
        L_[f"{pre}_l"], L_[f"{pre}_r"] = J[a], J[b]
    for nm, sh in (("l", L_["shoulder_l"]), ("r", L_["shoulder_r"])):   # clavicles leave the neck pit like handlebars
        L_[f"collarbone_{nm}"] = J["neck"] + (sh - J["neck"]) * 0.85 + np.array([0, -rise])
        steps["landmarks"].append((LineString([tuple(J["neck"]), tuple(J["neck"] + (sh - J["neck"]) * 0.45 + np.array([0, rise * 0.4])), tuple(L_[f"collarbone_{nm}"])]).buffer(w * 0.6), COL["landmarks"], 0.9))
    wa, wb = J["waist"] - chest_n * bd["waist"] * hu, J["waist"] + chest_n * bd["waist"] * hu
    L_["waist_l"], L_["waist_r"] = (wa, wb) if wa[0] <= wb[0] else (wb, wa)
    for nm in ("l", "r"):
        kn = L_[f"knee_{nm}"]; hip = L_[f"hip_{nm}"]; d_ = kn - hip; n_ = np.array([-d_[1], d_[0]]) / (np.hypot(*d_) or 1)
        side = 1 if n_[0] * (1 if nm == "r" else -1) > 0 else -1
        L_[f"knee_{nm}_out"] = kn + n_ * side * 0.22 * hu * bd["limb"]; L_[f"knee_{nm}_in"] = kn - n_ * side * 0.2 * hu * bd["limb"]
    for k, p in L_.items():
        steps["landmarks"].append((Point(p).buffer(0.09 * hu), COL["landmarks"], 0.95)); A[k] = (float(p[0]), float(p[1]))
    return steps, A, style


def proportion_check(F, style, used=None, rs=None):
    T = load_templates()["body"]; style = T.get("aliases", {}).get(style, style); S = dict(T["styles"][style]); m = body_measure(F); probs = []; rep = {}
    if rs and rs.get("ratio_system", "measured") != "measured":   # golden/silver divisions replace the measured targets (labelled)
        name, sets, R = ratio_system("body", rs, used)
        tgt = (1 + 5 ** 0.5) / 2 if name == "golden" else 2 ** 0.5
        if "legs" in sets:
            S["crotch_frac"] = {"value": round(1 / (1 + tgt) if name == "golden" else tgt / (1 + tgt), 4), "spread": 0.02, "n": 0, "source": "unsupported", "cites": [sets["legs"]["evidence"]]}
    hf = V(T["checks"]["heads_fail"], used, "body.heads_fail"); ff = V(T["checks"]["frac_fail"], used, "body.frac_fail")
    for key in ("heads", "crotch_frac", "knee_in_leg", "elbow_at_waist", "arm_equal", "shoulder_line", "forearm_to_upper_arm"):
        if key not in S: continue
        want = V(S[key], used, f"body.{style}.{key}"); got = m[key]; spread = S[key].get("spread")
        if key == "arm_equal": bad = got > want; tol = want
        elif key == "heads":
            tol = max(hf, spread or 0); bad = abs(got - want) > tol
            if S[key].get("allowed"): lo_, hi_ = S[key]["allowed"]; bad = not lo_ <= got <= hi_
        elif key in ("elbow_at_waist",): tol = spread or 0.15; bad = abs(got - want) > tol
        else: tol = max(spread or 0, ff); bad = abs(got - want) > tol
        rep[key] = {"measured": round(got, 3), "template": want, "tol": tol}
        if bad:
            probs.append({"code": "PROPORTION", "where": f"body.{key}", "detail": f"{key} {got:.2f} vs template {want} (+-{tol}) for style {style}",
                          "fix": "fix the doll (style bone table / ik targets) to the template, then rebuild the limbs on it", "severity": "FAIL"})
    return probs, rep


def construction_check(st):
    """landmark error per feature vs its template, centre line, eye line, spacing, proportions; + estimated values used"""
    import figure as FG
    probs, stats, used = [], {}, {}
    cons = getattr(st, "constructs", {})
    T = load_templates()["head"]; C = T["checks"]
    lw, lf = V(C["landmark_warn"], used, "head.landmark_warn"), V(C["landmark_fail"], used, "head.landmark_fail")
    cf, ef, sf = V(C["centre_fail"], used, "head.centre_fail"), V(C["eye_line_fail"], used, "head.eye_line_fail"), V(C["spacing_fail"], used, "head.spacing_fail")
    for key, c in cons.items():
        used.update(c.get("used", {}))
        if not key.startswith("head."): continue
        name = key.split(".", 1)[1]; face = getattr(st, "faces", {}).get(c.get("face") or name)
        if face is None or "measured" not in face:
            probs.append({"code": "CONSTRUCTION_UNUSED", "where": key, "detail": "a head template with no face built on it (`face {\"on\": \"@head.NAME\"}`)",
                          "fix": "build the face on the template", "severity": "WARN"}); continue
        h = float(c["spec"]["h"]); A = c["anchors"]; M = face["measured"]
        At = dict(A)   # an eye is measured by its corners, so its template point is the midpoint of the template corners
        for nm in ("l", "r"):
            if f"eye_{nm}.inner" in A: At[f"eye_{nm}"] = tuple((np.asarray(A[f"eye_{nm}.inner"]) + np.asarray(A[f"eye_{nm}.outer"])) / 2)
        err, how = compare({k: v for k, v in M.items() if k != "far_near"}, At, h); stats[f"{key}.landmark_error"] = {k: round(v, 3) for k, v in err.items()}; stats["compare"] = how
        for k, e in err.items():
            if e > lf: probs.append({"code": "LANDMARK", "where": f"{key}.{k}", "detail": f"{k} is {e * 100:.1f}% of the head height off its template", "fix": "place it on the template line (`on`)", "severity": "FAIL"})
            elif e > lw: probs.append({"code": "LANDMARK", "where": f"{key}.{k}", "detail": f"{k} is {e * 100:.1f}% off its template", "fix": "nudge it onto the template", "severity": "WARN"})
        # centre line: nose / mouth / chin on the turned centre line
        cl = LineString([A["crown"], A["hairline"], A["brow_c"], A["eye_c"], A["nose_tip"], A["mouth_c"], A["chin"]])
        for k in ("nose_tip", "mouth_c", "chin"):
            if k in M:
                dcl = cl.distance(Point(M[k])) / h
                if dcl > cf: probs.append({"code": "CENTRE_LINE", "where": f"{key}.{k}", "detail": f"{k} sits {dcl * 100:.1f}% of the head height off the turned centre line", "fix": "put it on the centre line", "severity": "FAIL"})
        fr = T.get("far_eye_ratio")   # 3/4 views: the far eye's drawn width vs the near eye's (measured 0.69 +- 0.18, n=111)
        if fr and "far_near" in M:
            stats[f"{key}.far_eye_ratio"] = round(M["far_near"][0], 3)
            if abs(M["far_near"][0] - fr["value"]) > 2 * fr["spread"]:
                probs.append({"code": "FAR_EYE_RATIO", "where": key, "severity": "WARN", "detail": f"far/near eye width {M['far_near'][0]:.2f} vs measured {fr['value']} +- {fr['spread']} (n={fr['n']})", "fix": "narrow the far eye (turn the head) or check the turn"})
        M = {k: v for k, v in M.items() if k != "far_near"}
        # eye line: both eyes on the template eye line
        if ("eye_l.inner" in M or "eye_l" in M) and ("eye_r.inner" in M or "eye_r" in M):
            el = LineString([A["eye_l.outer"], A["eye_l.inner"], A["eye_c"], A["eye_r.inner"], A["eye_r.outer"]])
            for nm in ("l", "r"):
                pt_ = M.get(f"eye_{nm}", M.get(f"eye_{nm}.inner")); de = el.distance(Point(pt_)) / h
                if de > ef: probs.append({"code": "EYE_LINE", "where": f"{key}.eye_{nm}", "detail": f"eye_{nm} is {de * 100:.1f}% off the eye line", "fix": "both eyes sit on the eye line", "severity": "FAIL"})
            kk = "eye_{}.inner" if ("eye_l.inner" in M and "eye_r.inner" in M) else "eye_{}"; At_ = At if kk == "eye_{}" else A
            gap_t = np.hypot(*(np.asarray(At_[kk.format("r")]) - np.asarray(At_[kk.format("l")]))); gap_m = np.hypot(*(np.asarray(M[kk.format("r")]) - np.asarray(M[kk.format("l")])))
            rel = abs(gap_m - gap_t) / max(gap_t, 1e-6); stats[f"{key}.spacing_error"] = round(float(rel), 3)
            if rel > sf: probs.append({"code": "FEATURE_SPACING", "where": key, "detail": f"eye spacing {rel * 100:.0f}% off the template (gap about one eye width)", "fix": "space the eyes by the template", "severity": "FAIL"})
    for key, c in cons.items():   # hand / foot / garment / prop / effect / horror / scene template checks
        if key.split(".")[0] in ("hand", "foot", "garment", "prop", "effect", "horror", "scene"):
            probs += c.get("probs", []); used.update(c.get("used", {})); stats[f"{key}.report"] = c.get("report")
    for key, c in cons.items():
        if not key.startswith("body."): continue
        F = getattr(st, "figures", {}).get(c["figure"])
        if F is None: continue
        p, rep = proportion_check(F, c["style"], used, c.get("rs")); probs += p; stats[f"{key}.proportions"] = rep
    uns = {k: v for k, v in used.items() if v.get("source") == "unsupported"}
    if uns:
        probs.append({"code": "UNSUPPORTED_DIVISION", "where": ", ".join(sorted(uns)), "severity": "WARN",
                      "detail": "this drawing uses golden/silver divisions the measured book data do NOT support: " + "; ".join(f"{k} ({v['value']})" for k, v in sorted(uns.items())),
                      "fix": "fine as a deliberate style choice; drop `divisions` to follow the measured templates"})
    used = {k: v for k, v in used.items() if v.get("source") not in ("measured", "supported", "weak")}
    stats["estimated_values_used"] = sorted(used)
    est = {k: v for k, v in used.items() if v.get("source") == "estimated"}
    if est:
        used = est
        probs.append({"code": "TEMPLATE_ESTIMATED", "where": "templates", "detail": f"{len(used)} template values are estimated (not yet measured): " + ", ".join(sorted(used)[:8]) + ("..." if len(used) > 8 else ""),
                      "fix": "load the measured specs (TEMPLATES/*.md) into easel/templates", "severity": "WARN", "values": used})
    return probs, stats


def facing_check(st):
    """FACING_MISMATCH (FAIL): adjacent segments twisted past the hard limit, or front and back cues contradicting each other; SEGMENT_TWIST (WARN) past the soft limit"""
    import figure as FG
    probs = []
    for name, F in getattr(st, "figures", {}).items():
        Y = F["meta"].get("yaw"); cues = F.get("cues", [])
        if Y:
            for (a, b), (soft, hard) in FG.TWIST_LIMITS.items():
                d = FG.yaw_diff(Y[a], Y[b]); src = FG.TWIST_SOURCE.get((a, b), "estimated limit")
                if d > hard: probs.append({"code": "FACING_MISMATCH", "where": f"{name}: {a} / {b}", "severity": "FAIL", "detail": f"{a} yaw {Y[a]:.0f} and {b} yaw {Y[b]:.0f} differ by {d:.0f} deg (limit {hard}; {src})", "fix": "turn the segments toward each other: the body twists gradually along the chain"})
                elif d > soft: probs.append({"code": "SEGMENT_TWIST", "where": f"{name}: {a} / {b}", "severity": "WARN", "detail": f"{a} / {b} twist {d:.0f} deg exceeds {soft} ({src})", "fix": "spread the twist over more segments"})
            for c in cues:
                y = Y.get(c["segment"], Y["pelvis"])
                if (c["side"] == "front" and FG.is_back(y)) or (c["side"] == "back" and FG.is_front(y)):
                    probs.append({"code": "FACING_MISMATCH", "where": f"{name}: {c['segment']}", "severity": "FAIL", "detail": f"{c['side']} cue '{c['cue']}' on segment {c['segment']} whose yaw is {y:.0f}", "fix": "draw only the cues that face the viewer on this segment"})
        else:
            front = [c for c in cues if c["side"] == "front"]; back = [c for c in cues if c["side"] == "back"]
            if front and back:   # no yaw declared, yet a front (face, navel...) sits on a pelvis drawn from behind (the round glute arc / wrapped thigh)
                probs.append({"code": "FACING_MISMATCH", "where": f"{name}: pelvis", "severity": "FAIL", "detail": f"front cues ({', '.join(c['cue'] for c in front)}) with back cues on the same figure ({', '.join(c['cue'] for c in back)}): upper body from the front, hips from behind",
                              "fix": "declare figure {\"yaw\": {...}} so a front pelvis gets the groin Y and the thighs start at the crease"})
        f_seg = {c["segment"] for c in cues if c["side"] == "front" and c["cue"] != "face"}; b_seg = {c["segment"] for c in cues if c["side"] == "back"}
        for sg in f_seg & b_seg: probs.append({"code": "FACING_MISMATCH", "where": f"{name}: {sg}", "severity": "FAIL", "detail": f"front and back cues together on {sg}", "fix": "a segment faces one way"})
    return probs


def workflow_check(st):
    """the books' order: plan/thumb -> construct -> rough -> ink -> colour"""
    has_ink = any(L.kind == "vector" and L.name.startswith(("ink", "face_ink", "hair_ink")) and L.items for L in st.layers)
    has_fig = bool(getattr(st, "figures", {})) or bool(getattr(st, "faces", {}))
    cons = getattr(st, "constructs", {})
    if has_ink and has_fig and not cons:
        return [{"code": "CONSTRUCTION_MISSING", "where": "workflow", "detail": "figure/face ink exists without construction layers (construct_head / construct_body)",
                 "fix": "construct first, then build the face/limbs on the template anchors", "severity": "WARN"}]
    return []


# ================================================================= the 3D rig as guides (Phase 7)
def construct_rig(F, built, show):
    """F from figure.pose_rig + built from figure.rig_parts -> guide pieces: the primary line of action, secondary lines, cross-section rings (the same rings the
    surface is lofted from, so a ring always matches the contour it explains), joints sized by depth, contact points. Each ring is drawn only where it faces the viewer."""
    import figure as FG
    meta = F["meta"]; rig = meta["rig"]; hu = meta["hu"]; J = {k: np.asarray(v, float) for k, v in F["joints"].items()}; parts = built["parts"]
    W = max(.5, hu * .03); pieces = []
    if "line" in show:
        chain = [J["crown"], (J["neck"] + J["head_c"]) / 2, J["neck"], (J["neck"] + J["waist"]) / 2, J["waist"], J["pelvis"]]
        stand = "n" if (meta.get("planted") or ["n"])[0] == "n" else "f"
        chain += [J[f"kn_{stand}"], J[f"an_{stand}"]]
        pieces.append((LineString([tuple(p) for p in pen.catmull_rom([tuple(p) for p in chain], samples=8, tension=.5)]).buffer(W * 1.4), "#2a9d55", .9))
    if "secondary" in show:
        for s_ in ("n", "f"):
            for a, b, c in (("sh", "el", "wr"), ("hip", "kn", "an")):
                pieces.append((LineString([tuple(J[f"{a}_{s_}"]), tuple(J[f"{b}_{s_}"]), tuple(J[f"{c}_{s_}"])]).buffer(W * .7), "#7fb9ff" if s_ == "n" else "#c9ddf5", .9))
        hl = "sh_n", "sh_f"
        pieces.append((LineString([tuple(J["sh_n"]), tuple(J["sh_f"])]).buffer(W), "#d9534f", .9))
        pieces.append((LineString([tuple(J["hip_n"]), tuple(J["hip_f"])]).buffer(W), "#d9534f", .9))
    if "rings" in show:   # cross-sections from the actual lofts (torso stations, limb stations): a ring seen in the same projection as its contour
        for pn, P in parts.items():
            for M in P["meshes"]:
                if M.shape[0] < 5: continue
                step = max(1, int(M.shape[0] / 5)) if pn != "torso" else 1
                xy, z = FG._project_mesh(M, rig, hu)
                for i in range(0, M.shape[0], step):
                    ring = xy[i]; zr = z[i]; zc = float(zr.mean())
                    vis = zr - zc
                    runs = []; cur = []
                    idx = list(range(ring.shape[0])) + [0]
                    for j in idx:
                        if vis[j] >= 0: cur.append(tuple(ring[j]))
                        else:
                            if len(cur) >= 2: runs.append(cur)
                            cur = []
                    if len(cur) >= 2: runs.append(cur)
                    for run in runs: pieces.append((LineString(run).buffer(W * .42), "#3d8fd6" if pn == "torso" else "#5ba7a0", .85))
    if "joints" in show:
        for k in ("pelvis", "waist", "neck", "chin", "sh_n", "sh_f", "el_n", "el_f", "wr_n", "wr_f", "hip_n", "hip_f", "kn_n", "kn_f", "an_n", "an_f"):
            if k not in J: continue
            base = k.replace("_n", "_l").replace("_f", "_r") if False else k
            depth = rig["depth"].get(k[:-1] + (rig["near"] if k.endswith("_n") else rig["far"]) if k[-2:] in ("_n", "_f") else k, 0.0)
            pieces.append((Point(J[k]).buffer(max(1.0, hu * .07) * (1 + .05 * depth)), "#7a1f1b", .95))
    if "contact" in show:
        for c in rig.get("contacts") or []:
            n = c["part"]; side = n.split("_")[-1] if "_" in n else None
            name = {"foot": "an_", "hand": "wr_", "elbow": "el_", "knee": "kn_"}.get(n.split("_")[0]); key = None
            if name and side in ("l", "r"): key = name + ("n" if side == rig["near"] else "f")
            elif n in ("seat", "pelvis"): key = "pelvis"
            if key in J: pieces.append((Point(J[key]).buffer(hu * .12), "#e0a100", .9))
    return pieces


# ===================================================================== head form (phase 13): authored view keys on a 3D scaffold
# Why keys rather than one rotated solid: anime heads are not projections (the far cheek notch, the V jaw, the nose breaking the far contour around 60 degrees,
# the triangular side eye are all art decisions), and a single mesh made the features ride like a rotated mask (Mitch's review, 2026-11-08). So the outline is
# authored per view (front, 3/4, near-profile, profile; interpolated between), a character's proportions are applied to every key, and features are anchored on a
# surface model so spacing, foreshortening and far-side compression are measured and per-view cheats are a table, not accidents.
# Frame: head units, y crown (-0.5) -> chin (+0.5), x + toward image right at yaw 0, z toward the viewer; yaw + turns the face to image right, pitch + nods down.
# Numbers below: 'measured' = _research/How-to-draw-books/DATA/characters/heads.json style 'anime|f|view:front' medians; 'book' cited; everything else estimated.
FORM_BASE = {   # the neutral character system (q); every entry may be overridden per character in templates/head.json "characters"
    "sex": "f", "age": 27,
    "hw": .362,          # half head width at the cheekbone. measured anime|f front head_width 0.721 (n=22) /2 = .36; authored Vesna ~.38. estimated between
    "jaw": 1.0,          # multiplier on the width of the jaw flank about the chin axis. estimated
    "chin_w": .052,      # half width of the chin's flat. estimated
    "chin_y": .5,        # chin bottom. definition of H
    "gonion": 0.0,       # 0 = V jaw, 1 = a square jaw corner. estimated
    "cheek": 0.0,        # cheek fullness delta on the cheek points. estimated
    "fh": 1.0,           # forehead width factor. estimated
    "eye_y": .051,       # measured anime|f front eye_line .551 (n=18)
    "eye_cx": .192,      # half spacing. measured eye_centre_spacing .353 (n=42) /2 = .176; authored Vesna .20: art decision, between
    "eye_w": .208,       # eye width. measured median .181 (n=42), authored Vesna .237 and Mira .22, which read better: art decision between, estimated
    "eye_h": 1.0,        # opening height factor on the glyph
    "eye_tilt": 7.0,     # deg, outer corner up. measured characters/eyes.json age:adult tilt median 5.4 (n=6)
    "iris": .56,         # iris rx / half eye width. eyes.json adult iris_w .41 of chord -> .82 of half width is the book's realistic span; anime authored ~.52-.6
    "iris_tall": 1.42,   # iris ry / rx. estimated from authored Vesna (22/16) and the 'tall oval iris heroine' eye types
    "wing": 1.0,         # upper lash wing size. estimated
    "lash": 1.0,         # upper lash thickness. estimated
    "lash_low": .55,     # lower lid line weight. estimated
    "brow_y": -.07,      # measured (.087 as anime line; lowered to sit on the larger eye like the authored faces)  # was anime|f front brow_line .413 (n=8)
    "brow_w": 1.0, "brow_thick": 1.0, "brow_arch": 1.0, "brow_tilt": 0.0, "brow_gap": 1.0,   # estimated
    "nose_y": .235,      # measured anime|f front nose_line .735 (n=11)
    "nose_len": 1.0, "nose_size": 1.0,
    "mouth_y": .335,     # measured anime|f front mouth_line .847 (n=11); moved up .012 toward authored Vesna/Mira (.325): compact muzzle read better
    "mouth_w": .094,     # half width. measured .129 (n=25) -> .065, smile sheets .149, authored Vesna .19 -> .095, 3q .172: art decision, estimated
    "lip_full": 1.0,     # lip thickness factor. estimated
    "lip_color": 1.0,    # 0 = no lip colour shape (a line and a shadow): the usual masculine treatment. estimated
    "ear_top": .022, "ear_bot": .238,    # measured anime|f front ear_top_line .522, ear_bot_line .738 (n=17)
    "ear_size": 1.0,
    "neck_w": .15,      # half width. book manga_big p69 'between the pupil centres, thicker for masculine'; measured spacing .353/2 = .176, slimmed .8 for the feminine neck. estimated
    "neck_len": .36,     # chin to sternal notch at the front. estimated from authored Vesna/Mira
    "wrinkle": 0.0,      # 0..1 age lines. book manga_big p81-83 stage 4-5. amount estimated
    "droop": 0.0,        # 0..1 lid and jowl droop. estimated
    "asym": {},          # controlled per-feature identity asymmetry, {"eye_y": d, "brow_y": d, "mouth_x": d, "eye_w": d} (d is added on image-right, subtracted on image-left; head units)
}
FORM_FEATURES = ("eye_y", "eye_cx", "eye_w", "eye_h", "eye_tilt", "iris", "brow_y", "nose_y", "mouth_y", "mouth_w", "ear_top", "ear_bot")
AGE_BANDS = [   # age (years) -> deltas on the base system. book: manga_big p81-83 aging stages; measured: DATA/manga_big age_series, characters/heads.json age:child (eye_line .621 n=2, head_width .857 n=13, eye_width .193 n=16), age:elder front (eye_line .433, eye_width .129, n=1). The amounts are interpolated between those and are estimates. Age is only ever a proportion/character parameter on neutral faces.
    (5,  dict(hw=.415, jaw=.88, chin_y=.40, eye_y=.115, eye_w=.232, eye_h=1.22, iris=.66, brow_y=-.04, nose_y=.238, mouth_y=.315, neck_w=.115, neck_len=.3, chin_w=.07)),
    (10, dict(hw=.395, jaw=.92, chin_y=.44, eye_y=.09, eye_w=.22, eye_h=1.12, iris=.62, brow_y=-.055, nose_y=.24, mouth_y=.33, neck_w=.122, neck_len=.36, chin_w=.06)),
    (16, dict(hw=.372, jaw=.97, chin_y=.48, eye_y=.06, eye_w=.212, eye_h=1.05, iris=.58, neck_w=.135, neck_len=.42)),
    (30, dict()),
    (45, dict(hw=.37, jaw=1.03, eye_w=.2, eye_h=.92, wrinkle=.25, droop=.15, lip_full=.92, cheek=.008)),
    (62, dict(hw=.368, jaw=1.08, eye_w=.186, eye_h=.8, wrinkle=.65, droop=.45, lip_full=.75, cheek=.016, brow_thick=.85, nose_size=1.12, ear_size=1.1, neck_w=.15, chin_w=.06)),
    (80, dict(hw=.362, jaw=1.1, eye_w=.172, eye_h=.68, wrinkle=1.0, droop=.8, lip_full=.55, cheek=.02, brow_thick=.7, nose_size=1.2, ear_size=1.18, neck_w=.14, chin_w=.065)),
]
SEX_DELTAS = {"m": dict(hw=.372, jaw=1.1, chin_w=.075, gonion=.55, eye_w=.19, eye_h=.78, eye_tilt=4.0, iris=.5, wing=.15, lash=.5, lash_low=.4, brow_y=-.098, brow_thick=1.7, brow_arch=.55, nose_size=1.12, nose_len=1.05, mouth_w=.09, lip_full=.55, lip_color=0.0, ear_size=1.05, neck_w=.178, neck_len=.33)}   # measured anime|m front: eye_width .177 (n=32), eye_aspect .617 (n=24), mouth_width .172 (n=28), jaw_width .464 (n=26); neck book 'thicker for masculine' (manga_big p69); the rest estimated


def character_system(c=None):
    """(q) the merged proportion system for a character: base, then sex, then age band interpolation, then the character's own entries. c: None | a dict | a name in templates/head.json 'characters'"""
    c = dict(c or {}) if not isinstance(c, str) else dict(load_templates()["head"].get("characters", {}).get(c) or _bad_character(c))
    q = {k: (dict(v) if isinstance(v, dict) else v) for k, v in FORM_BASE.items()}
    sex = c.get("sex", q["sex"]); q["sex"] = sex
    if sex in SEX_DELTAS: q.update(SEX_DELTAS[sex])
    if "age" in c:
        a = float(c["age"]); q["age"] = a
        for k in set().union(*(set(d) for _, d in AGE_BANDS)):
            base = q[k]; xs = [b[0] for b in AGE_BANDS]
            vals = [float(d.get(k, base)) for _, d in AGE_BANDS]
            if sex == "m" and k in ("eye_w", "eye_h", "neck_w", "jaw", "chin_w"):   # the age deltas are written for the feminine base: carry them as ratios on the masculine one
                ref = FORM_BASE[k]; vals = [base * v / ref for v in vals]
            q[k] = float(np.interp(a, xs, vals))
    for k, v in c.items():
        if k not in ("sex", "age"): q[k] = v
    return q


def _bad_character(c):
    raise BadOp(f"unknown character '{c}'", "add it to templates/head.json 'characters' or pass an inline dict")


def _key_outlines(q):
    """the four authored views as {yaw: {point: (x, y, z)}}, facing +x (image right); z = depth used by the pitch warp. near = toward the viewer's side of the skull (image left)"""
    H_, J, Cw, Cy, Go, Ch, Fh = q["hw"] / .368, float(q["jaw"]), float(q["chin_w"]) / .052, float(q["chin_y"]), float(q["gonion"]), float(q["cheek"]), float(q["fh"])
    nz = float(q["nose_size"]); nl = float(q["nose_len"]); lf = float(q["lip_full"]); dc = Cy - .5   # dc moves the chin and everything hung on it (child: shorter)
    def chain(a, b, n=7):
        """7 points along a cheek line where the profile's bridge/tip/lips/groove live; collapsed onto the cheek in front and 3/4"""
        a, b = np.array(a, float), np.array(b, float); return [a + (b - a) * (i + 1) / (n + 1) for i in range(n)]
    # ---- front. Jaw flank passes through ~.255 at the mouth line (authored Vesna .256): a V with a slightly convex flank
    fro = {"crown": (0, -.5, 0), "fh_f": (.285 * Fh, -.37, .06), "tmp_f": (.352, -.16, .03), "orb_f": (.372, .02, .02), "chk_f": (.368 + Ch, .13, .05)}
    jx = lambda y: (.05 * Cw * J + .05 * Go) + ((.368 + Ch) - (.05 * Cw * J + .05 * Go)) * (1 - ((y - .13) / (.478 + dc - .13)) ** (1.75 - .5 * Go)) if y < .478 + dc else .05 * Cw * J + .05 * Go   # one continuous jaw curve from the cheek to the chin: convex, V-shaped, wider when squared by the gonion
    fro["lw_f"] = (jx(.325 + dc * .7) * J ** .5, .325 + dc * .7, .2); fro["cs_f"] = (.065 * Cw * J + .055 * Go, .478 + dc, .28); fro["chin"] = (0, Cy, .3)
    for i_, (nm, y_) in enumerate(zip(("nb_f", "nt_f", "nu_f", "lu_f", "lm_f", "ll_f", "gr_f"), np.linspace(.13, .325 + dc * .7, 9)[1:-1])): fro[nm] = (float(jx(float(y_)) * (1 + (J ** .5 - 1) * (y_ - .13) / .195)), float(y_), .05 + .15 * (i_ + 1) / 8)
    near = {"cs_n": "cs_f", "lw_n": "lw_f", "chk_n": "chk_f", "orb_n": "orb_f", "tmp_n": "tmp_f", "fh_n": "fh_f"}
    for n_, f_ in near.items(): fro[n_] = (-fro[f_][0], fro[f_][1], fro[f_][2])
    fro["jw_n"] = (-(abs(fro["chk_n"][0]) + abs(fro["lw_n"][0])) / 2 - .036 * Go, (fro["chk_n"][1] + fro["lw_n"][1]) / 2, .1)   # the near jaw corner sits between cheek and flank; the gonion pushes it out
    # ---- 3/4 (35 degrees): the far side is forehead, orbit notch, cheekbone bump, short jaw flank; the near side is the side plane of the skull with the jaw corner; the chin is off-axis
    q34 = {"crown": (-.01, -.5, 0), "fh_f": (.272 * Fh, -.39, .22), "tmp_f": (.34, -.2, .2), "orb_f": (.312, -.028, .24), "chk_f": (.327 + Ch, .105, .22),
           "lw_f": (.268 * J, .325 + dc * .7, .3), "cs_f": (.195 + .022 * Go, .472 + dc, .38), "chin": (.138, Cy, .4), "cs_n": (.056 - .03 * Cw - .05 * Go, .465 + dc, .32),
           "lw_n": (-.165 * J - .06 * Go, .34 + dc * .7, .08), "jw_n": (-.315 * J - .05 * Go, .205 + dc * .3, -.05), "chk_n": (-.382 - Ch, .06, -.12), "orb_n": (-.405, -.06, -.16), "tmp_n": (-.4, -.2, -.14), "fh_n": (-.3 * Fh, -.4, -.06)}
    for nm, p in zip(("nb_f", "nt_f", "nu_f", "lu_f", "lm_f", "ll_f", "gr_f"), chain(q34["chk_f"][:2], q34["lw_f"][:2])): q34[nm] = (p[0], p[1], .22 + .08 * (.5))
    # ---- near profile (62): the nose has broken the far contour; the far eye is a sliver
    nose_tip_62 = .408 + .08 * (nz - 1)
    q62 = {"crown": (-.01, -.5, 0), "fh_f": (.258 * Fh, -.42, .3), "tmp_f": (.345, -.235, .3), "orb_f": (.338, -.052, .32), "chk_f": (.312, .03, .34), "nb_f": (.33, .115, .36),
           "nt_f": (nose_tip_62, .205 + .0, .44), "nu_f": (.332, .247, .36), "lu_f": (.338 + .03 * (lf - 1), .3, .36), "lm_f": (.312, .328, .34), "ll_f": (.33 + .03 * (lf - 1), .362, .36), "gr_f": (.3, .405 + dc * .6, .34), "lw_f": (.308 * J, .455 + dc * .9, .36), "cs_f": (.268 + .01 * Go, .5 + dc, .36),
           "chin": (.215, Cy + .012, .32), "cs_n": (.122 - .03 * Go, .482 + dc, .2), "lw_n": (-.02 - .05 * Go, .422 + dc * .9, .02), "jw_n": (-.185 * J - .04 * Go, .275 + dc * .4, -.15), "chk_n": (-.35 - Ch, .135, -.3), "orb_n": (-.425, -.05, -.34), "tmp_n": (-.395, -.285, -.28), "fh_n": (-.24 * Fh, -.44, -.14)}
    # ---- profile (90): separately authored facial line (nasion step, nose, lips, chin recessed behind the nose-chin line, book TEMPLATES/heads profile, characters NOTES 126)
    tip = .448 + .08 * (nz - 1) + .03 * (nl - 1)
    pro = {"crown": (-.03, -.5, 0), "fh_f": (.2 * Fh, -.435, .3), "tmp_f": (.335, -.255, .33), "orb_f": (.348, -.062, .35), "chk_f": (.318, .022, .36), "nb_f": (.372, .118, .4),
           "nt_f": (tip, .205 * nl + .2 * (1 - nl) * 0, .46), "nu_f": (.355, .25, .4), "lu_f": (.388 + .045 * (lf - 1), .305, .38), "lm_f": (.335, .331, .35), "ll_f": (.372 + .045 * (lf - 1), .364, .37), "gr_f": (.316, .408 + dc * .6, .34), "lw_f": (.337 * J, .456 + dc * .9, .35), "cs_f": (.296 + .012 * Go, .505 + dc, .32),
           "chin": (.255, Cy + .016, .3), "cs_n": (.142 - .035 * Go, .482 + dc, .16), "lw_n": (.0 - .06 * Go, .432 + dc * .9, .04), "jw_n": (-.135 * J - .05 * Go, .285 + dc * .4, -.18), "chk_n": (-.405 - Ch, .13, -.36), "orb_n": (-.475, -.075, -.4), "tmp_n": (-.415, -.3, -.32), "fh_n": (-.225 * Fh, -.45, -.16)}
    return {0: fro, 35: q34, 62: q62, 90: pro}


OUT_ORDER = ["crown", "fh_f", "tmp_f", "orb_f", "chk_f", "nb_f", "nt_f", "nu_f", "lu_f", "lm_f", "ll_f", "gr_f", "lw_f", "cs_f", "chin", "cs_n", "lw_n", "jw_n", "chk_n", "orb_n", "tmp_n", "fh_n"]
OUT_CORNERS = {"chin"}
YAW_KEYS = [0, 35, 62, 90]


def _zf(x, y):
    """depth of the front surface: a plane that wraps (parabola in plan), so the eye plane is flatter than an ellipsoid and the features do not ride off the side. estimated from the books' box-with-cut-planes construction, TEMPLATES/heads.md step 1-2"""
    return float(np.interp(y, [-.42, -.1, .05, .2, .35, .5], [.2, .3, .33, .335, .315, .27])) * (1 - .9 * (x / .4) ** 2)


def _rot(p, yaw, pitch):
    x, y, z = float(p[0]), float(p[1]), float(p[2]); c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)); cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    x1 = x * c + z * s; z1 = -x * s + z * c
    return np.array([x1, y * cp + z1 * sp, -y * sp + z1 * cp])


# per-view art cheats: (|yaw|, value). A table, not an accident, and every entry is overridable per character/op via "view_overrides": {"far_eye_dx": [[35, -.02], ...]}. All estimated by eye.
VIEW_CHEATS = {
    "far_eye_dx": [(0, 0), (20, -.008), (35, -.034), (55, -.042), (62, -.03), (90, 0)],    # far eye pulled in from the contour: its outer corner must stay inside
    "near_eye_dx": [(0, 0), (35, .012), (62, -.02), (90, .015)],                              # near eye shifted toward the nose a little: it never leaves the face plane
    "far_eye_w": [(0, 1), (35, .62), (55, .48), (62, .3), (72, .26), (90, .3)],                 # far eye width factor (floor keeps it readable)
    "near_eye_w": [(0, 1), (35, .9), (62, .68), (90, .56)],                                    # near eye width factor
    "mouth_near": [(0, 1), (35, .95), (62, .68), (90, .55)], "mouth_far": [(0, 1), (35, .62), (62, .28), (90, .12)],
    "nose_axis_k": [(0, 1), (35, .92), (62, .88), (90, .85)],                                  # the nose sits slightly inside the surface axis so it does not touch the far contour early
    "ear_w": [(0, .32), (20, .5), (35, .72), (62, .95), (90, 1.0)],                             # ear width foreshortening
    "ear_dx": [(0, .02), (35, -.012), (62, -.02), (90, -.03)],
}


def _cheat(name, ay, ov=None):
    tbl = (ov or {}).get(name, VIEW_CHEATS[name]); return float(np.interp(ay, [p[0] for p in tbl], [p[1] for p in tbl]))


class HeadForm:
    """the constructed head for one (character, view, expression): named outline points and feature anchors in head units and on screen. Everything the painter draws hangs on these."""
    def __init__(s, q, at, H, yaw=0.0, pitch=0.0, roll=0.0, overrides=None, jaw_drop=0.0, cheek_lift=0.0, soft_far=False):
        s.soft_far = bool(soft_far); s.q, s.at, s.H, s.yaw, s.pitch, s.roll = q, np.array(at, float), float(H), float(yaw), float(pitch), float(roll)
        s.ay = abs(s.yaw); s.fsign = 1.0 if s.yaw >= 0 else -1.0; s.near = -s.fsign; s.far = s.fsign; s.ov = overrides or {}
        keys = _key_outlines(q); ay = min(s.ay, 90.0); ks = YAW_KEYS; j = max(0, min(int(np.searchsorted(ks, ay, side="right")) - 1, len(ks) - 2)); t = (ay - ks[j]) / (ks[j + 1] - ks[j])
        pts = {}
        for n in OUT_ORDER:
            a = np.array(keys[ks[j]][n], float); b = np.array(keys[ks[j + 1]][n], float); pts[n] = a + (b - a) * t
        # acting on the outline: the jaw hinge lowers the chin; a smile lifts and fills the cheeks
        if jaw_drop:
            for n, f in [("chin", 1.0), ("cs_f", 1.0), ("cs_n", 1.0), ("lw_f", .72), ("lw_n", .72), ("gr_f", 1.0), ("ll_f", .55), ("jw_n", .3)]:
                pts[n] = pts[n] + np.array([0, f * .1 * jaw_drop, 0])
        if cheek_lift:
            for n, f in [("chk_f", 1.0), ("chk_n", 1.0), ("lw_f", .7), ("lw_n", .7)]:
                pts[n] = pts[n] + np.array([.008 * cheek_lift * f * (1 if n.endswith("f") else -1), -.012 * cheek_lift * f, 0])
        # mirror to the yaw side, pitch by depth (points in front of the head centre move down as the head nods: lines bow on the form)
        cp, sp = math.cos(math.radians(s.pitch)), math.sin(math.radians(s.pitch))
        s.out3 = {n: np.array([p[0] * s.fsign, p[1] * cp + p[2] * sp, p[2]]) for n, p in pts.items()}
        s.out = {n: s.scr(p) for n, p in s.out3.items()}
        s.t_nose = float(np.clip((ay - 45) / 22, 0, 1))   # how far the nose belongs to the contour rather than the interior
        s.profile = float(np.clip((ay - 58) / 26, 0, 1))  # how far the eye and mouth use the side construction
        s._anchors()

    def scr(s, p):
        """head-unit (x, y) in the posed frame -> canvas: roll about the head centre. p may be (x, y) or (x, y, z)"""
        p = np.asarray(p, float); c, sn = math.cos(math.radians(s.roll)), math.sin(math.radians(s.roll))
        x, y = p[..., 0] * c - p[..., 1] * sn, p[..., 0] * sn + p[..., 1] * c
        return s.at + s.H * np.stack([x, y], axis=-1)

    def sp(s, X, Y, dz=0.0):
        """a point on the face surface (head coordinates) -> posed head units"""
        return _rot((X, Y, _zf(X, Y) + dz), s.yaw, s.pitch)

    def point(s, X, Y, dz=0.0): return s.scr(s.sp(X, Y, dz))

    def _anchors(s):
        q = s.q; A = {}; ay = s.ay; ov = s.ov; asym = q.get("asym") or {}; s.eyes = {}
        for side in (-1, 1):
            is_far = (side == s.far)
            if is_far and ay > (78 if s.soft_far else 66): continue    # the far eye has rounded the face (level 2: it narrows away over 62-78 degrees instead of vanishing)
            d = float(asym.get("eye_y", 0.0)) * side; dw = float(asym.get("eye_w", 0.0)) * side; dx_ = _cheat("far_eye_dx", ay, ov) * s.far if is_far else _cheat("near_eye_dx", ay, ov) * s.far
            X = side * float(q["eye_cx"]); Y = float(q["eye_y"]) + d
            P = s.sp(X, Y); P = P + np.array([dx_, 0, 0])
            k = _cheat("far_eye_w", ay, ov) if is_far else _cheat("near_eye_w", ay, ov)
            if is_far and s.soft_far and ay > 62: k *= max(.25, 1 - (ay - 62) / 16 * .75)
            s.eyes[side] = dict(side=side, far=is_far, anchor=P, scr=s.scr(P), a=float(q["eye_w"] + dw) / 2, wk=k, X=X, Y=Y)
        s.brow = {side: {"Y": float(q["brow_y"]) + float(asym.get("brow_y", 0.0)) * side} for side in s.eyes}
        k_ax = _cheat("nose_axis_k", ay, ov)
        nose_z = float(np.interp(ay, [0, 35, 62, 90], [.075, .075, .082, .082])) * float(q["nose_size"])
        A["nose"] = _rot((0, float(q["nose_y"]), _zf(0, q["nose_y"]) + nose_z), s.yaw * k_ax if ay < 45 else s.yaw, s.pitch)
        A["nose_top"] = _rot((0, float(q["brow_y"]) + .09, _zf(0, q["brow_y"] + .09) - .02), s.yaw, s.pitch)
        my = float(q["mouth_y"]); mx = float(asym.get("mouth_x", 0.0))
        A["mouth"] = _rot((mx, my, _zf(0, my) + .01), s.yaw, s.pitch)
        A["axis"] = {"top": _rot((0, -.42, _zf(0, -.42)), s.yaw, s.pitch), "brow": _rot((0, float(q["brow_y"]), _zf(0, q["brow_y"])), s.yaw, s.pitch), "chin": _rot((0, float(q["chin_y"]), _zf(0, q["chin_y"])), s.yaw, s.pitch)}
        s.A = A
        # ear on the side plane: x = the skull side, z just behind the centre (book manga_big p78 'slightly behind vertical'; TEMPLATES/heads step 9)
        s.ears = {}
        for side in (-1, 1):
            is_near = side == s.near
            if not is_near and ay > 12: continue
            X = side * (float(q["hw"]) + .006); dx = _cheat("ear_dx", ay, ov) * s.far
            top = _rot((X, float(q["ear_top"]), -.03), s.yaw, s.pitch) + np.array([dx, 0, 0]); bot = _rot((X, float(q["ear_bot"]), -.03), s.yaw, s.pitch) + np.array([dx, 0, 0])
            s.ears[side] = dict(top=top, bot=bot, k=_cheat("ear_w", ay, ov), side=side)

    def poly(s):
        return np.array([s.out[n] for n in OUT_ORDER])

    def contains_feature_margin(s):
        """(min over features of the distance to the outline, head units); + inside. A construction check: far features must stay inside the far contour"""
        from shapely.geometry import Point as _Pt, Polygon as _Pg
        pg = _Pg(s.poly()).buffer(0); out = {}
        for side, e in s.eyes.items():
            hw = e["a"] * e["wk"]; c = e["scr"]; ex = np.array([s.far * hw * s.H, 0]) if e["far"] else np.array([0.0, 0.0]); p = c + ex
            d = pg.exterior.distance(_Pt(*p)) * (1 if pg.contains(_Pt(*p)) else -1); out[f"eye_{'far' if e['far'] else 'near'}"] = d / s.H
        return out

    def ratios(s):
        """identity measure read off the construction: proportions that should not change with the view (fractions of the eye->chin span along the face axis)"""
        e = next(iter(s.eyes.values()))["anchor"]; chin = s.out3["chin"]; m = s.A["mouth"]; n = s.A["nose"]
        ec = float(chin[1] - e[1]) or 1e-6
        near = next((v for v in s.eyes.values() if not v["far"]), None)
        return {"nose_of_ec": (float(n[1]) - float(e[1])) / ec, "mouth_of_ec": (float(m[1]) - float(e[1])) / ec, "eye_w_over_ec": (2 * near["a"]) / ec if near else 0.0}


def form_guides(q, at, H, yaw, pitch, roll):
    """the scaffold as polylines (head construction: cranium, jaw, cheek, muzzle planes, centre and feature lines, ear disc); nothing is drawn with these unless guides are asked for"""
    F = HeadForm(q, at, H, yaw, pitch, roll); out = {}
    def ring3(pts): return F.scr(np.array([_rot(p, yaw, pitch) for p in pts]))
    th = np.linspace(0, 2 * math.pi, 49)
    rx, ry, rz = float(q["hw"]) + .02, .395, .42
    out["cranium_h"] = ring3([(rx * math.sin(t), -.13, rz * math.cos(t)) for t in th]); out["cranium_v"] = ring3([(0, -.13 - ry * math.cos(t), rz * math.sin(t)) for t in th]); out["cranium_s"] = ring3([(rx * math.sin(t), -.13 - ry * math.cos(t), 0) for t in th])
    out["centre"] = ring3([(0, y, _zf(0, y) + (.09 * np.exp(-((y - float(q["nose_y"])) / .05) ** 2))) for y in np.linspace(-.45, float(q["chin_y"]), 30)])
    for lab, y in (("brow", q["brow_y"]), ("eye", q["eye_y"]), ("nose", q["nose_y"]), ("mouth", q["mouth_y"])):
        out[f"line_{lab}"] = ring3([(x, float(y), _zf(x, float(y))) for x in np.linspace(-.36, .36, 21)])
    out["muzzle"] = ring3([(.15 * math.sin(t), float(q["nose_y"]) + .16 * (1 - math.cos(t)) * .5 - .02, _zf(.15 * math.sin(t), float(q["mouth_y"])) + .012) for t in th])     # the mouth barrel. estimated, TEMPLATES/heads.md muzzle
    side = F.near if yaw != 0 else -1
    jx = float(q["hw"]) * .9; out["jaw_plane"] = ring3([(side * jx, -.05, -.05), (side * jx * .96, .16, -.06), (side * jx * float(q["jaw"]) * .78, .3, .1), (side * .06, float(q["chin_y"]), .24)])
    out["cheek_plane"] = ring3([(side * .34, .0, .16), (side * .3, .22, .22), (side * .1, .28, .3)])   # the cheekbone-to-mouth plane change. estimated
    out["forehead_plane"] = ring3([(-.28, -.12, _zf(.28, -.12)), (0, -.3, _zf(0, -.3)), (.28, -.12, _zf(.28, -.12))])
    out["ear_disc"] = ring3([(side * (float(q["hw"]) + .004), float(q["ear_top"]) + (float(q["ear_bot"]) - float(q["ear_top"])) * (.5 - .5 * math.cos(t)), -.03 + .07 * math.sin(t)) for t in th])
    return out
