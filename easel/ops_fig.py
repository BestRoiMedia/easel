"""easel ops for figures, inking-from-forms and effects (registered into ops.HANDLERS). See OP_DOC_FIG."""
import copy, math
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from core import pen, BadOp, Layer
import gestures as GS
import render as R

OP_DOC_FIG = r"""
FIGURES (NOTES_characters.md)
 figure   {"name": "kai", "layer": "pose", "root": P (pelvis), "height": units | "hu": units, "style": real|hero|comic|chibi|
           mascot, "build": heroine|hero_m|child, "facing": 1|-1, "angles": {chest, abdomen, neck, head, pelvis_tilt,
           arm_near_upper, ..., foot_near} (WORLD degrees, y down), "ik": {"wr_n": P, "an_f": P, "bend_an_f": -1},
           "gesture": {"pts": [head, mid, foot]} (line of action the spine follows), "ground_y": y, "planted": ["n","f"]}
           -> guide capsules, torso masses, cross-section ellipses, the line of action; anchors @fig.NAME.<joint>
 limb     {"figure", "bone": upper_arm_n|forearm_n|thigh_n|calf_n|..._f|neck, "layer", "id", "fill", "flex": 0..1, "scale"}
           asymmetric two-sided contour (offset muscle peaks, trowel forearm, 3-bump elbow/knee, narrow joints)
 torso    {"figure", "layer", "id", "fill", "bust": true}   ribcage + pelvis masses with a waist pinch, trapezius, shoulders
 fist     {"figure", "side": "n"|"f", "layer", "id", "fill", "dir": deg, "scale"}    foot {"figure", "side", ...}
 face     {"figure" | "at": P, "hu", "yaw", "pitch", "roll", "style": exaggerated|simple|real, "type": heroine|fierce|cute|
           hero_m|cool|elder, "eye": {lid_cover, tilt, iris_h}, "layer", "id", "colors": {skin, white, iris, pupil, lid,
           lip, lip_hi, brow, line}, "light_side": -1|1}   3D-ish head: eye line, centre line, brow/nose/mouth/ears by
           style; polygonal eyes with heavy upper lid + lid shadow on the iris + 2 highlights; lower-lip highlight
 hair     {"layer", "id", "skull": "face:head" | SHAPE, "hu", "mass": [P..], "volume": 0.12, "face_window": [P..],
           "tufts": 9, "tuft_zone": [P..], "fill", "locks": [[P..]..], "lock_color", "strands": [{"points", "color"}]}
           outline first, then tufts; lock lines tapered from the root
 folds    {"figure", "garment": REGION|ITEM, "pins": ["el_n", {"cinch": [P, P]}, {"hem": [P, P]}], "cloth": soft|stiff, "layer"}
 smooth_forms {"layers": [layers], "sigma": 3, "keep_corner": 70, "ids": [..], "skip": [..]}   flowing contours from faceted forms; true corners stay pinned (run before forms_to_flats)
 forms_to_flats {"layer": "flats", "sources": [layers]}   visible part of each form -> fill regions (sources hidden)
 ink_forms {"layer": "ink", "sources": [layers], "outer", "inner", "kick": 0.5, "colors": {fill name | item id: line colour}}
           contour ink with T-junction kicks; coloured line art (e.g. {"skin": "skinline"}: warm brown on skin)
 plan     {"values": {"light": 0.78, "half": 0.52, "dark": 0.24}, "focal": P, "notes"}   mass-first scheme (Speed)
 mass     {"tone": light|half|dark|0..1, "poly": [P..] | "from": "silhouette", "layer": "masses", "draft": true}
 thumb    {"size": 48}   tiny thumbnail kept as a reference layer
 edges    {"target": INK_ITEM, "spans": [{"at": [u0, u1], "mode": lost|soft|firm|hard, "item": k}], "auto": true, "focal": P}
          lost/found edges on LINE items only (fills untouched: silhouette checks never break)
 style    {"name": "anime"}   preset: weights, light, figure/face defaults (STYLE_PRESETS); later ops still override
FACING: figure {"yaw": {"head", "chest", "pelvis", "thigh_n/f", "shin_n/f", "foot_n/f"}, "body_yaw": 0}  degrees: 0 faces the viewer, -90/+90 side, +-180 back; unset segments inherit along the twist chain
 anatomy {"figure", "layer", "parts": [navel, sternum, collarbones, hip_bones, centre_seam, kneecaps, spine, shoulder_blades, glutes], "color"}  cues only on segments facing the right way
CONSTRUCTION (templates/*.json; check --construction; look construction)
 construct_head {"name", "figure" | "at" + "h", "view": front|3q|profile, "turn", "tilt", "roll", "style": anime|realistic|chibi,
                 "type": heroine|hero|child|elder, "scale"}  guide layer + anchors @head.NAME.{crown, hairline, brow_c, brow_l,
                 eye_c, eye_l, eye_l.inner/.outer/.top/.bottom, nose_tip, mouth_c, mouth_l/r, cheek_l/r, jaw_l/r, chin, ear_l.top/.bottom, neck_l/r}
 construct_body {"figure", "name", "style", "eye_level_y", "steps"}  box / robot / masses / landmarks guide layers + anchors
                 @body.NAME.{neck_pit, collarbone_l/r, shoulder_l/r, chest_bottom, waist_l/r, waist_c, navel, hip_l/r, crotch,
                 elbow_l/r, wrist_l/r, knee_l/r, knee_l_out/_in, ankle_l/r}
 face {"on": "@head.NAME", "offsets": {"eye_l": [dx, dy], "nose", "mouth"}, "geom": {...}}  every feature from the template
 hair {"on": "@head.NAME"}; any point may be {"head": NAME, "uv": [x, y]} (x -1..1 across, y crown -1 .. chin 1) on the head surface
EFFECTS / HORROR (NOTES_inking_effects_horror.md)
 spot_blacks {"source": "flats", "layer": "blacks", "regions", "forms", "amount": 0.24, "rim_gap": 0.8, "light",
              "drop_detail": [layers], "keep": [item ids], "color": "ink"}
 ghost    {"layer", "id", "shape": SHAPE | "source": ITEM|REGION, "color", "alpha": 0.45, "breaks": 0.3, "fade_feet": true,
           "halo": 6, "halo_color": "ink"}
 anomaly  {"layer", "id", "anchor": REGION|ITEM|{"shape"}, "kind": eyes|face|hand|silhouette, "at": P, "size", "color",
           "visibility": 0.15, "in_dark": true}   refuses unless the anchor is in the darkest quartile of the picture
 vignette {"layer", "center": P, "r", "steps": 4, "spread": 0.22, "strength": 0.6, "color": "ink"}  quantised dark falloff
 fog      {"layer", "region": REGION|{"shape"}, "levels": 3, "density": 0.6, "scale": 6, "color", "opacity": 0.35}
 speedlines {"layer", "region", "angle", "count", "length": [0.25, 0.8], "groups": [[3, 8], [1.5, 3]], "weight": [0.6, 2.2],
             "keep_out": REGION, "color"}
 focuslines {"layer", "center": P, "inner": 60, "outer": 200, "count", "spikes": 0, "weight": [0.5, 3.5], "wedge": 0..1}
 burst    {"layer", "at": P, "r": [30, 70], "spikes": 11, "fill", "line": "outer"}
 weapon   {"layer", "id", "cover": [POLYGON...] (optional, parts drawn in front), "axis": [P, P] | "attach": {"figure", "grips": [{"hand": "n", "at": 0.3}, {"hand": "f", "at": 0.7}]}
           (or one grip + "dir" + "length"), "parts": [{"part": pommel|grip|guard|blade|shaft|cap|ferrule|head|collar, "len",
           "width": w | [base, mid, tip] (fractions of the length), "material": steel|blackened|brass|wood_haft|lacquer|
           leather_wrap|cord_wrap, "color", "wrap": spiral|lattice, "profile", "bevel", "fuller", "edge", "shape"}],
           "band_color", "edge_color", "hand_fill", "hand_back_layer", "hand_front_layer"}   parts on one axis, a band at every
           boundary, two-plane steel, continuous edge line, streaks, grain, wraps; gripping hands in two layers
 armor_plate {"layer", "id", "center", "half_w", "n", "lame_h", "overlap", "curve", "direction", "fill", "rivets"}
 shade preset "horror_under" = point light BELOW the form (under-lighting), hard 2-level cel, cold rim
"""


def _fig(st, name):
    F = getattr(st, "figures", {}).get(name)
    if F is None: raise BadOp(f"no figure '{name}'", "create it with {\"op\": \"figure\", ...}")
    return F


def _layer(st, name, kind="vector"):
    import ops as OPS
    return OPS.ensure_layer(st, name, kind)


def _put(st, L, it):
    import ops as OPS
    OPS.put_item(st, L, it)


def _shape_item(st, iid, geom, fill, spec, extra=None):
    col = st.color(fill) if fill else None
    it = {"id": iid, "kind": "shape", "spec": dict(spec, fill=fill), "pieces": [(geom, col, 1.0)] if col else [],
          "centre": None, "widths": None, "geom": geom, "color": fill}
    if extra: it.update(extra)
    return it


def _stroke_item(st, iid, strokes, color, spec, op=1.0):
    """centreline-mode stroke item from [{points, widths, opacity?}]"""
    import ops as OPS
    sp = dict(spec, color=color, centreline=[{k: v for k, v in s.items() if k in ("points", "widths", "opacity")} for s in strokes])
    sp.setdefault("opacity", op)
    return sp


def h_figure(st, op, oid):
    import figure as FG
    op = dict(getattr(st, "style_preset", {}).get("figure", {}), **{k: v for k, v in op.items() if v is not None})
    F = FG.pose(op)
    J, meta = F["joints"], F["meta"]
    if not hasattr(st, "figures"): st.figures = {}
    F["spec"] = {k: v for k, v in op.items() if k not in ("op", "label")}
    st.figures[op["name"]] = F; st.dolls[op["name"]] = J
    for k, p in J.items(): st.anchors[f"fig.{op['name']}.{k}"] = p
    L = _layer(st, op.get("layer", "pose"), "guide"); hu = meta["hu"]; pieces = []
    bd = FG.BUILDS[meta["build"]]
    torso = FG.torso_polygon(J, meta, bd)
    pieces.append((torso, "#d9534f", 0.25)); pieces.append((pen.ink_outline(torso, 0.5, st.light), "#d9534f", 0.9))
    for name, a, b in meta["bones"][4:]:
        g, _ = pen.tube([J[a], J[b]], [0.3 * hu, 0.22 * hu], round=0.3)
        far = name.endswith("_f"); c = "#e8a09c" if far else "#d9534f"
        pieces.append((g, c, 0.3)); pieces.append((pen.ink_outline(g, 0.5, st.light), c, 0.9))
    hc = J["head_c"]; pieces.append((pen.ellipse(hc[0], hc[1], 0.39 * hu, 0.5 * hu), "#d9534f", 0.3))
    for k in ("neck", "waist", "pelvis"):   # cross-section ellipses (direction of hems, belts, collars)
        ang = meta["angles"]["chest" if k == "neck" else "abdomen"] + 90
        e = pen.ellipse(J[k][0], J[k][1], 0.6 * hu, 0.12 * hu, rotate=ang)
        pieces.append((e.exterior.buffer(0.35), "#3d8fd6", 0.8))
    for k, p in J.items(): pieces.append((pen.ellipse(p[0], p[1], max(0.8, hu * 0.05)), "#7a1f1b", 0.9))
    if meta.get("gesture"):
        pieces.append((LineString(meta["gesture"]).buffer(0.6), "#2a9d55", 0.9))
    if meta.get("ground_y") is not None:
        pieces.append((LineString([(0, meta["ground_y"]), (st.w, meta["ground_y"])]).buffer(0.4), "#3d8fd6", 0.6))
    iid = st.new_item_id(f"fig_{op['name']}")
    _put(st, L, {"id": iid, "kind": "guide", "spec": op, "pieces": pieces, "centre": None, "geom": None})
    st.op_info.update({"joints": {k: [round(v[0], 1), round(v[1], 1)] for k, v in J.items()}, "hu": round(hu, 2),
                       "angles": {k: round(v, 1) for k, v in meta["angles"].items()}})


def h_limb(st, op, oid):
    import figure as FG
    F = _fig(st, op["figure"]); J, meta = F["joints"], F["meta"]; hu = meta["hu"]
    bone = op["bone"]; table = {b[0]: b for b in meta["bones"]}
    if bone not in table: raise BadOp(f"unknown bone '{bone}'", f"bones: {', '.join(table)}")
    _, a, b = table[bone]; kind = bone.rsplit("_", 1)[0] if bone not in ("neck",) else "neck"
    kind = {"upper_arm": "upper_arm", "forearm": "forearm", "thigh": "thigh", "calf": "calf", "neck": "neck"}.get(kind)
    if kind is None: raise BadOp(f"bone '{bone}' has no limb profile", "upper_arm_*, forearm_*, thigh_*, calf_*, neck")
    medial = J["pelvis"] if kind in ("thigh", "calf") else ((np.asarray(J["neck"]) + np.asarray(J["waist"])) / 2).tolist()
    if op.get("medial"): medial = GS.pt(op["medial"], st)
    bscale = FG.BUILDS[meta["build"]]["limb"] * float(op.get("scale", 1.0)) * (FG.BUILDS[meta["build"]].get("arm", 1.0) if kind in ("upper_arm", "forearm") else 1.0)
    poly, outer, inner = FG.limb_polygon(J[a], J[b], kind, hu, medial, float(op.get("flex", 0.0)), bscale)
    Y_ = meta.get("yaw"); bd_ = FG.BUILDS[meta["build"]]
    is_thigh = kind == "thigh"; front_hip = is_thigh and Y_ is not None and not FG.is_back(Y_["pelvis"])
    if front_hip:   # the thigh starts at the inguinal crease (hip point -> crotch): it never wraps across a front pelvis
        side = bone.rsplit("_", 1)[1]; an_, cr_, af_ = (np.asarray(q, float) for q in FG.groin_points(J, meta, bd_))
        outer = an_ if side == "n" else af_; t_ = (cr_ - outer) / (np.hypot(*(cr_ - outer)) or 1); kn_ = np.asarray(J[b], float)
        n_ = np.array([-t_[1], t_[0]]); n_ = n_ if (kn_ - outer) @ n_ > 0 else -n_; big = 8 * hu
        keep = Polygon([tuple(outer - t_ * big), tuple(cr_ + t_ * big), tuple(cr_ + t_ * big + n_ * big), tuple(outer - t_ * big + n_ * big)]).buffer(0)
        poly = poly.buffer(0.12 * hu * bscale).buffer(-0.12 * hu * bscale).intersection(keep)
        if poly.geom_type != "Polygon": poly = max(poly.geoms, key=lambda g: g.area)
        _cue(F, "pelvis", "inguinal", "front")
    elif is_thigh and op.get("cap", True) and Y_ is None:
        _cue(F, "pelvis", "thigh_wrap", "back")   # a capped thigh wraps its round contour across the pelvis: reads as a rear
    if op.get("cap", True) and not front_hip:   # joint discs so neighbouring limbs read as one continuous form
        rr = 0.06 * hu * bscale   # fillet the cap into the limb: no notch where they meet
        poly = unary_union([poly, _joint_cap(J[a], J[b], _cap(kind, hu) * bscale * float(op.get("cap_scale", 1.0)))]).buffer(rr).buffer(-rr)
    L = _layer(st, op.get("layer", "body")); iid = op.get("id") or st.new_item_id(bone)
    _put(st, L, _shape_item(st, iid, poly, op.get("fill", "skin"), {k: v for k, v in op.items() if k not in ("op", "label", "layer", "id")},
                            {"contours": {"outer": outer, "inner": inner, "a": J[a], "b": J[b]}}))
    st.op_info["item"] = iid


def _cue(F, segment, cue, side):
    """records that a drawn feature implies a facing: front cues belong on front-facing segments, back cues on back-facing ones"""
    F.setdefault("cues", [])
    if not any(c["segment"] == segment and c["cue"] == cue for c in F["cues"]): F["cues"].append({"segment": segment, "cue": cue, "side": side})


def _joint_cap(a, b, r):
    """joint mass: an egg leaning along the bone (blunt end at the joint), never a compass disc (CURVE_CIRCULAR)"""
    from shapely import affinity
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; n = float(np.hypot(*d)) or 1.0
    ang = math.degrees(math.atan2(d[1], d[0])); c = a + d / n * r * 0.12
    t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    g = Polygon([(c[0] + r * 1.15 * math.cos(q) * (1 + 0.22 * math.cos(q)) + r * 0.05 * math.sin(3 * q),   # lopsided both ways + a little flat: no span is a compass arc
                  c[1] + r * 0.88 * math.sin(q) * (1 + 0.15 * math.sin(q)) + r * 0.06 * math.cos(2 * q)) for q in t]).buffer(0)
    return affinity.rotate(g, ang, origin=tuple(c))


def _cap(kind, hu): return {"upper_arm": 0.27, "forearm": 0.18, "thigh": 0.38, "calf": 0.2, "neck": 0.2}[kind] * hu


def h_torso(st, op, oid):
    import figure as FG
    F = _fig(st, op["figure"]); J, meta = F["joints"], F["meta"]; bd = FG.BUILDS[meta["build"]]
    g = FG.torso_polygon(J, meta, bd)
    if meta.get("yaw") is None: _cue(F, "pelvis", "glute_arc", "back")   # the undeclared pelvis is a round egg with an arc under it: the rear of a figure
    if op.get("bust", True):
        b = FG.bust_shapes(J, meta, bd)
        if b is not None: g = unary_union([g, b]).buffer(0.3).buffer(-0.3)
    L = _layer(st, op.get("layer", "body")); iid = op.get("id") or "torso"
    _put(st, L, _shape_item(st, iid, g, op.get("fill", "skin"), {k: v for k, v in op.items() if k not in ("op", "label", "layer", "id")}))
    st.op_info["item"] = iid


def h_fist(st, op, oid):
    import figure as FG
    F = _fig(st, op["figure"]); J, meta = F["joints"], F["meta"]; s = op.get("side", "n")
    d = op.get("dir", meta["angles"]["arm_near_lower" if s == "n" else "arm_far_lower"])
    g, lines, thumb = FG.fist(J[f"wr_{s}"], d, meta["hu"], op.get("thumb_side", 1), op.get("scale", 1.0) * FG.BUILDS[meta["build"]]["limb"])
    L = _layer(st, op.get("layer", "body")); iid = op.get("id") or f"fist_{s}"
    _put(st, L, _shape_item(st, iid, g, op.get("fill", "skin"), {k: v for k, v in op.items() if k not in ("op", "label", "layer", "id")}))
    dl = _layer(st, op.get("detail_layer", "details"))
    w = st.weights["detail"]
    strokes = [{"points": [list(p) for p in ln], "widths": [w * 0.4, w, w * 0.9]} for ln in lines]
    import brushes
    strokes = [dict(s_, widths=np.interp(np.linspace(0, 1, 2), [0, 1], [w * 0.3, w]).tolist()) for s_ in strokes]
    thumb_line = list(thumb.exterior.coords)
    import ops as OPS
    sp = {"centreline": strokes, "color": op.get("line", "ink")}
    _put(st, dl, OPS.gen_stroke(st, sp, dl, f"{iid}_knuckles"))


def h_foot(st, op, oid):
    import figure as FG
    F = _fig(st, op["figure"]); J, meta = F["joints"], F["meta"]; s = op.get("side", "n")
    g, wl = FG.foot(J[f"an_{s}"], J[f"toe_{s}"], meta["hu"], op.get("scale", 1.0), int(op.get("wraps", 0)))
    L = _layer(st, op.get("layer", "body")); iid = op.get("id") or f"foot_{s}"
    _put(st, L, _shape_item(st, iid, g, op.get("fill", "skin"), {k: v for k, v in op.items() if k not in ("op", "label", "layer", "id")}))
    if wl:
        import ops as OPS
        D = _layer(st, op.get("detail_layer", "details")); w = st.weights["detail"] * 0.8
        strokes = []
        for ln in wl:
            seg = LineString(ln).intersection(g.buffer(-0.3))
            if seg.geom_type == "LineString" and seg.length > 2:
                C = np.asarray(seg.coords); dense, _ = pen.resample([tuple(p) for p in C], 0.5); uu = np.linspace(0, 1, len(dense))
                strokes.append({"points": dense.tolist(), "widths": (w * (0.25 + 0.9 * np.sin(np.pi * uu) ** 0.6)).tolist()})
        if strokes: _put(st, D, OPS.gen_stroke(st, {"centreline": strokes, "color": op.get("wrap_color", "ink")}, D, f"{iid}_wraps"))


def _face_expression(out, ctl, hu):
    """figure.face has lines, not lid surfaces: expression bends what it drew. Brow ends move (inner by brow_in and brow_furrow, outer by brow_out), mouth corners by smile, and an open mouth gets a cavity. Amounts estimated in head units from expression.EMOTIONS' ranges."""
    from shapely.geometry import Polygon
    k_b = .05 * hu; head_x = float(np.mean([p[0] for ln in out["lines"].values() for p in ln]))
    for nm, ln in list(out["lines"].items()):
        if not nm.startswith("brow"): continue
        pts = [np.array(p, float) for p in ln]; inner_first = abs(pts[0][0] - head_x) < abs(pts[-1][0] - head_x); n = len(pts)
        for i, p in enumerate(pts):
            t = i / (n - 1) if inner_first else 1 - i / (n - 1)     # 0 at the inner end
            p[1] -= (ctl("brow_in") * (1 - t) + ctl("brow_out") * t) * k_b; p[1] += ctl("brow_furrow") * (1 - t) * k_b * .9
            p[0] += np.sign(head_x - p[0]) * ctl("brow_furrow") * (1 - t) * k_b * .4
        out["lines"][nm] = [tuple(p) for p in pts]
    m = out["lines"].get("mouth")
    if m:
        pts = [np.array(p, float) for p in m]; sm = ctl("smile") * .028 * hu; pts[0][1] -= sm; pts[-1][1] -= sm
        out["lines"]["mouth"] = [tuple(p) for p in pts]
        op_ = ctl("mouth_open")
        if op_ > .15:
            cav = [tuple(p) for p in pts] + [tuple(p + np.array([0, op_ * .1 * hu])) for p in pts[::-1]]
            out["shapes"]["mouth_cavity"] = Polygon(cav).buffer(0)


def h_face(st, op, oid):
    import figure as FG, ops as OPS
    spec = dict(getattr(st, "style_preset", {}).get("face", {}), **{k: v for k, v in op.items() if v is not None})
    con = None
    if op.get("on"):   # placed ON a construct_head: centre, size, turn and every feature line come from the template
        ref = op["on"].lstrip("@"); ref = ref if ref.startswith("head.") else f"head.{ref}"
        con = getattr(st, "constructs", {}).get(ref)
        if con is None: raise BadOp(f"no construct '{op['on']}'", "run construct_head first")
        cs = con["spec"]; spec.update({"at": cs["at"], "hu": cs["h"], "yaw": cs["turn"], "pitch": cs["tilt"], "roll": cs["roll"],
                                       "geom": dict(con["geom"], **(op.get("geom") or {}))})
        if cs["style"] in ("anime", "chibi"): spec["style"] = "anime"   # the anime eye recipe, fitted to the template boxes
    if op.get("figure") and con is None:
        F = _fig(st, op["figure"]); J, meta = F["joints"], F["meta"]
        spec.setdefault("at", J["head_c"]); spec.setdefault("hu", meta["hu"])
        spec.setdefault("roll", meta["angles"]["head"] + 90)
    spec["at"] = GS.pt(spec["at"], st)
    if op.get("expression") is not None:    # the same intent table as `head`: lids and mouth go in as eye-recipe numbers, brows and corners bend after the build
        import expression as EXP
        ctl_ = EXP.resolve(op["expression"])["controls"]; eye_ = dict(spec.get("eye") or {})
        base_ = FG.FACE_TYPE[spec.get("type", "heroine")]
        def _ctl(k): v = ctl_.get(k, 0.0); return (float(v.get("l", 0)) + float(v.get("r", 0))) / 2 if isinstance(v, dict) else float(v)
        eye_["lid_cover"] = float(np.clip(base_["lid_cover"] - .32 * _ctl("lid_up") + .4 * _ctl("squint"), 0, .85)); eye_["mouth_w"] = base_["mouth_w"] * (1 + .35 * _ctl("mouth_w") + .18 * _ctl("smile"))
        eye_["smirk"] = float(base_.get("smirk", .03)) + .06 * _ctl("smile"); spec["eye"] = eye_
        out = FG.face(spec); _face_expression(out, _ctl, float(spec["hu"]))
    else: out = FG.face(spec)
    for k in op.get("hide", []) or []:   # features covered by hair / props (e.g. the far brow under the bangs)
        out["shapes"].pop(k, None); out["lines"].pop(k, None)
    cols = {"skin": "skin", "white": "white", "iris": "iris", "pupil": "iris.deep3", "lid": "skin.deep", "lip": "lip", "lip_hi": "white",
            "brow": "hair", "line": "ink", "eye_hi": "white", "nose": "skin.shadow", "neck": "skin.shadow", "blush": "lip",
            "iris_ring": "iris.deep", "iris_glow": "iris.light", "lash": "hair.deep3", "iris_top": "iris.deep"}
    cols.update(op.get("colors", {}))
    name = op.get("name", "face"); L = _layer(st, op.get("layer", "face")); D = _layer(st, op.get("detail_layer", "face_ink"))
    head = out["shapes"]["head"]
    _put(st, _layer(st, op.get("head_layer", "body")), _shape_item(st, op.get("id", f"{name}_head"), head, cols["skin"], {"face": name}))
    order = [("cheek_shadow", "nose"), ("blush", "blush"), ("eye_white", "white"), ("iris", "iris"), ("iris_top", "iris_top"), ("iris_glow", "iris_glow"), ("iris_ring", "iris_ring"), ("lid_shadow", "lid"), ("lash", "lash"),
             ("pupil", "pupil"), ("eye_hi", "eye_hi"), ("eye_hi2", "eye_hi"), ("lip_lower", "lip"), ("lip_hi", "lip_hi"), ("nose_shadow", "nose"), ("nose_hi", "eye_hi")]
    for key, ck in order:
        for k, g in out["shapes"].items():
            if k == key or (k.startswith(key + "_") and not any(k.startswith(o2 + "_") for o2, _ in order if o2 != key and o2.startswith(key))):
                if g.is_empty: continue
                opa = {"lid_shadow": 0.55, "nose_shadow": 0.85, "blush": 0.22, "iris_glow": 0.7, "nose_hi": 0.6}.get(key, 1.0)
                if spec.get("style") == "anime": opa = {"blush": 0.16, "iris_glow": 0.85, "nose_shadow": 0.7, "lip_hi": 0.7}.get(key, opa)
                it = _shape_item(st, f"{name}_{k}", g, cols[ck], {"form": False, "ink": False})
                it["pieces"] = [(g, st.color(cols[ck]), opa)]
                _put(st, L, it)
    W = st.weights; lc = cols["line"]
    def stroke(key, pts, w0, w1, wmid=None, color=None, tip=0.15):
        n = len(pts); wmid = wmid if wmid is not None else max(w0, w1)
        dense, _ = pen.resample([tuple(p) for p in pen.catmull_rom([tuple(p) for p in pts], samples=8, tension=0.4)] if n > 2 else pts, 0.5)
        uu = np.linspace(0, 1, len(dense))
        sp = {"centreline": [{"points": dense.tolist(), "widths": np.interp(uu, [0, 0.5, 1], [w0, wmid, w1]).tolist()}], "color": color or lc}
        _put(st, D, OPS.gen_stroke(st, sp, D, f"{name}_{key}"))
    for k, pts in out["lines"].items():
        if k.startswith("lid_up"): stroke(k, pts, W["outer"] * 0.5, W["outer"] * 0.35, W["outer"] * 1.2)    # heavy upper lid
        elif k.startswith("lid_lo"): stroke(k, pts, W["hair"] * 0.15, W["hair"] * 0.15, W["hair"] * 1.1)
        elif k.startswith("lid_in"): stroke(k, pts, W["hair"] * 0.6, W["hair"] * 0.1, W["hair"] * 0.6, color=cols["lash"])
        elif k.startswith("fold"): stroke(k, pts, W["hair"] * 0.3, W["hair"] * 0.3, W["hair"] * 0.9)
        elif k.startswith("lash_lo"): stroke(k, pts, W["hair"] * 0.4, W["hair"] * 0.2, W["hair"] * 1.6, color=cols["lash"])
        elif k.startswith("lash"): stroke(k, pts, W["outer"] * 0.45, W["hair"] * 0.1, W["outer"] * 0.3)
        elif k.startswith("brow"): stroke(k, pts, W["detail"] * 0.5, W["detail"] * 0.12, W["detail"] * (0.8 if spec.get("style") == "anime" else 1.3), color=cols["brow"])
        elif k == "nose": stroke(k, pts, W["hair"] * 0.2, W["detail"] * 0.15, W["detail"] * 0.9)
        elif k == "mouth": stroke(k, pts, W["hair"] * 0.15, W["hair"] * 0.15, W["detail"] * 1.1)
        elif k == "lip_shade": stroke(k, pts, W["hair"] * 0.2, W["hair"] * 0.2, W["hair"] * 0.8, color=cols["nose"])
    for k, p in out["anchors"].items(): st.anchors[f"face.{name}.{k}"] = p
    if not hasattr(st, "faces"): st.faces = {}
    st.faces[name] = {"head": head, "meta": out["meta"]}
    fig_ = op.get("figure") or (con or {}).get("spec", {}).get("figure")
    if fig_ and fig_ in getattr(st, "figures", {}):
        _cue(st.figures[fig_], "head", "face", "front" if abs(float(spec.get("yaw", 0))) < 100 else "back")
    if con is not None:
        import construct as CN
        st.faces[name]["measured"] = CN.measure_face(out, spec); con["face"] = name
    st.op_info.update({"anchors": {k: [round(v[0], 1), round(v[1], 1)] for k, v in out["anchors"].items()}})


def h_hair(st, op, oid):
    import figure as FG, ops as OPS
    skull = op.get("skull", "face")
    if op.get("on"):   # hair on a construct_head: the skull is the face built on it
        ref = op["on"].lstrip("@"); ref = ref if ref.startswith("head.") else f"head.{ref}"
        c = getattr(st, "constructs", {}).get(ref)
        if c is None or not c.get("face"): raise BadOp(f"no face built on '{op['on']}'", "build the face with {\"on\": ...} first")
        skull = c["face"]
    if isinstance(skull, str):
        f = getattr(st, "faces", {}).get(skull.split(":")[0])
        if f is None: raise BadOp(f"no face '{skull}'", "make the face first or give skull as {\"shape\": SHAPE}")
        sk = f["head"]
    else: sk = OPS.region_of(st, skull)
    spec = dict(op); spec["mass"] = [GS.pt(p, st) for p in op.get("mass", [])] or None
    spec["face_window"] = [GS.pt(p, st) for p in op["face_window"]] if op.get("face_window") else None
    hu = float(op.get("hu") or (sk.bounds[3] - sk.bounds[1]))
    spec["hu"] = hu
    for k in ("bangs", "spikes"):
        if op.get(k): spec[k] = [dict(b, root=GS.pt(b["root"], st), tip=GS.pt(b["tip"], st)) for b in op[k]]
    if op.get("clumps"): spec["clumps"] = [dict(b, path=[GS.pt(p, st) for p in b["path"]]) for b in op["clumps"]]
    if op.get("angel_ring"): spec["angel_ring"] = dict(op["angel_ring"], c=GS.pt(op["angel_ring"]["c"], st))
    mass, locks, tips = FG.hair(spec, sk)
    L = _layer(st, op.get("layer", "hair")); iid = op.get("id", "hair")
    _put(st, L, _shape_item(st, iid, mass, op.get("fill", "hair"), {k: v for k, v in op.items() if k not in ("op", "label", "layer", "id")}))
    D = _layer(st, op.get("detail_layer", "hair_ink")); W = st.weights
    ex = spec.get("_extra", {})
    if ex.get("angel_ring") is not None and not ex["angel_ring"].is_empty:
        _put(st, D, {"id": f"{iid}_angel_ring", "kind": "material", "spec": {}, "pieces": [(ex["angel_ring"], st.color(op.get("ring_color", "hair.highlight")), 0.85)], "centre": None, "geom": None})
    if ex.get("ring_shadow") is not None and not ex["ring_shadow"].is_empty:
        D.items.insert(0, {"id": f"{iid}_ring_shadow", "kind": "material", "spec": {}, "pieces": [(ex["ring_shadow"], st.color(op.get("ring_shadow_color", "hair.deep")), 0.9)], "centre": None, "geom": None})
    if ex.get("angel_core") is not None and not ex["angel_core"].is_empty:
        _put(st, D, {"id": f"{iid}_angel_core", "kind": "material", "spec": {}, "pieces": [(ex["angel_core"], st.color(op.get("ring_core_color", "white")), 0.55)], "centre": None, "geom": None})
    if ex.get("lock_edges"):   # the separation line of every lock: thin at the root, fullest mid-way, a sharp point at the tip
        cl = []
        bnd = mass.boundary
        for e in ex["lock_edges"]:
            D_, _ = pen.resample([tuple(q) for q in e], 0.4); D_ = np.asarray(D_)
            inside = np.array([mass.buffer(0.3).contains(Point(q)) and bnd.distance(Point(q)) > 0.35 for q in D_])
            runs, i = [], 0
            while i < len(D_):   # interior runs only (the silhouette is inked by ink_forms), each extended to JOIN the contour
                if not inside[i]: i += 1; continue
                j = i
                while j < len(D_) and inside[j]: j += 1
                runs.append(D_[max(0, i - 4):min(len(D_), j + 4)]); i = j
            for C in runs:
                if len(C) < 3 or LineString(C).length < 2: continue
                u = np.linspace(0, 1, len(C))
                cl.append({"points": C.tolist(), "widths": (W["hair"] * (0.2 + 1.1 * np.sin(np.pi * np.clip(u * 0.9 + 0.05, 0, 1)) ** 0.8) * (1 - 0.9 * u ** 3)).tolist()})
        if cl: _put(st, D, OPS.gen_stroke(st, {"centreline": cl, "color": op.get("lock_color", "ink")}, D, f"{iid}_lock_edges"))
    if ex.get("bang_shadow") is not None and not ex["bang_shadow"].is_empty:
        Lf = _layer(st, op.get("bang_shadow_layer", "face"))
        Lf.items.insert(0, {"id": f"{iid}_bang_shadow", "kind": "material", "spec": {}, "pieces": []})   # under the eyes, over the skin
        _put(st, Lf, {"id": f"{iid}_bang_shadow", "kind": "material", "spec": {}, "pieces": [(ex["bang_shadow"], st.color(op.get("bang_shadow_color", "skin.shadow")), 1.0)], "centre": None, "geom": None})
    strokes = []
    for k, pts in enumerate(op.get("locks", [])):   # lock lines: heavy at the root region, flick out to a point
        P = [GS.pt(p, st) for p in pts]
        dense, _ = pen.resample(pen.catmull_rom(P, samples=10, tension=0.45), 0.6)
        ln = LineString(dense).intersection(mass.buffer(0.4))   # a lock that reaches the edge JOINS the contour (no near-miss)
        for seg in (getattr(ln, "geoms", None) or [ln]):
            if seg.geom_type != "LineString" or seg.length < 3: continue
            C = np.asarray(seg.coords); u = np.linspace(0, 1, len(C))
            w = W["inner"] * (0.25 + 0.9 * np.sin(np.pi * np.clip(u * 0.85 + 0.08, 0, 1)) ** 0.7) * (1 - 0.85 * u ** 2.5)
            strokes.append({"points": C.tolist(), "widths": w.tolist()})
    if strokes: _put(st, D, OPS.gen_stroke(st, {"centreline": strokes, "color": op.get("lock_color", "ink")}, D, f"{iid}_locks"))
    for k, s in enumerate(op.get("strands", [])):
        P = [GS.pt(p, st) for p in s["points"]]
        dense, _ = pen.resample(pen.catmull_rom(P, samples=10, tension=0.45), 0.6)
        C = np.asarray(dense); u = np.linspace(0, 1, len(C)); w = s.get("weight", W["hair"] * 1.6) * (0.3 + np.sin(np.pi * u)) * (1 - 0.8 * u ** 2)
        clip = mass.buffer(s.get("spill", 0.0))
        sp = {"centreline": [{"points": C.tolist(), "widths": w.tolist()}], "color": s.get("color", "accent")}
        it = OPS.gen_stroke(st, sp, D, f"{iid}_strand{k}")
        it["pieces"] = [(g.intersection(clip), c, o) for g, c, o in it["pieces"]]
        _put(st, D, it)
    flat = sk.buffer(0.05 * hu).difference(mass).area / max(sk.area, 1)
    top_vol = mass.bounds[1] < sk.bounds[1] - 0.05 * hu
    st.op_info.update({"item": iid, "tufts": len(tips), "volume_ok": bool(top_vol)})
    if not top_vol:
        st.problem("HAIR_FLAT", iid, "the hair sits on the skull line at the crown (less than 0.05 hu of volume)",
                   "raise volume or the mass above the crown: hair grows OUT from the skull", "WARN")


def h_folds(st, op, oid):
    import figure as FG, ops as OPS
    F = _fig(st, op["figure"]); J, meta = F["joints"], F["meta"]
    garment = OPS.region_of(st, op["garment"])
    pins = []
    for p in op.get("pins", []):
        if isinstance(p, dict):
            q = dict(p)
            for k in ("cinch", "hem"):
                if k in q: q[k] = [GS.pt(x, st) for x in q[k]]
            pins.append(q)
        else: pins.append(p)
    fl = FG.folds_for(J, meta, garment, pins, op.get("cloth", "soft"), op.get("seed", 3))
    W = st.weights; strokes = []
    for pts, kind in fl:
        dense, _ = pen.resample(pen.catmull_rom([tuple(p) for p in pts], samples=8, tension=0.4) if len(pts) > 2 else pts, 0.5)
        C = np.asarray(dense); u = np.linspace(0, 1, len(C))
        if kind == "v":   # fold V arms: the heaviest wrinkle lines, pressed at the pinch, flicked out
            w = W["inner"] * (0.4 + 0.8 * pen.smoothstep(0, 0.12, u)) * (1 - 0.9 * pen.smoothstep(0.35, 1, u))
        elif kind == "pull":   # pull lines: thinner than the garment outline, tapered both ends
            w = W["detail"] * 0.75 * np.sin(np.pi * u) ** 0.7 + 0.04
        elif kind in ("bending", "gathered"):   # pressed at the tension point, flicked out to a point (never blunt)
            w = W["detail"] * (0.35 + 0.85 * pen.smoothstep(0, 0.15, u)) * (1 - 0.92 * pen.smoothstep(0.3, 1, u))
        else: w = W["detail"] * 0.9 * np.sin(np.pi * u) ** 0.8 + 0.05
        strokes.append({"points": C.tolist(), "widths": w.tolist()})
    L = _layer(st, op.get("layer", "folds")); iid = op.get("id") or st.new_item_id("folds")
    if strokes:
        it = OPS.gen_stroke(st, {"centreline": strokes, "color": op.get("color", "ink"), "opacity": op.get("opacity", 1.0)}, L, iid)
        it["fold_kinds"] = [k for _, k in fl]; it["pull_peaks"] = [pk for pk in getattr(FG, "_LAST_PEAKS", [])]
        _put(st, L, it)
    st.op_info.update({"item": iid, "folds": [k for _, k in fl]})


def smooth_ring(xy, sigma, keep_corner=70.0):
    """flowing contour from a faceted one: resample, Gaussian along arc length, but pin true corners (hair tips, cuffs)"""
    import numpy as np
    from scipy.ndimage import gaussian_filter1d as G
    P = np.asarray(xy, float)[:, :2]
    if len(P) > 1 and np.allclose(P[0], P[-1]): P = P[:-1]
    seg = np.hypot(*(np.roll(P, -1, 0) - P).T); L = float(seg.sum())
    if L < sigma * 8 or len(P) < 5: return np.vstack([P, P[0]])
    step = max(sigma / 3.0, 0.15); n = max(16, int(L / step)); s0 = np.r_[0, np.cumsum(seg)]; t = np.linspace(0, L, n, endpoint=False)
    Q = np.c_[np.interp(t, s0, np.r_[P[:, 0], P[0, 0]]), np.interp(t, s0, np.r_[P[:, 1], P[0, 1]])]
    k = max(2, int(round(sigma / (L / n)))); a = Q - np.roll(Q, k, 0); b = np.roll(Q, -k, 0) - Q
    turn = np.degrees(np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))))
    corners = [i for i in range(n) if turn[i] > keep_corner and turn[i] >= turn[np.arange(i - k, i + k + 1) % n].max() - 1e-9]
    corners = sorted(c for j, c in enumerate(corners) if not j or c - corners[j - 1] > k)
    sg = sigma / (L / n)
    if not corners: R = np.c_[G(Q[:, 0], sg, mode="wrap"), G(Q[:, 1], sg, mode="wrap")]; return np.vstack([R, R[0]])
    out = []; m = len(corners)
    for j in range(m):
        i0, i1 = corners[j], corners[(j + 1) % m] + (n if j == m - 1 else 0)
        S_ = Q[np.arange(i0, i1 + 1) % n]
        if len(S_) < 4: out.append(S_[:-1]); continue
        R = np.c_[G(S_[:, 0], sg, mode="nearest"), G(S_[:, 1], sg, mode="nearest")]
        u = np.linspace(0, 1, len(R))[:, None]; R += (S_[0] - R[0]) * (1 - u) + (S_[-1] - R[-1]) * u          # corners stay exactly where they were
        out.append(R[:-1])
    R = np.vstack(out); return np.vstack([R, R[0]])


def smooth_geom(g, sigma, keep_corner=70.0):
    from shapely.geometry import Polygon
    polys = []
    for q in pen._polys(g):
        try:
            from shapely.validation import make_valid
            r = make_valid(Polygon(smooth_ring(q.exterior.coords, sigma, keep_corner), [i.coords for i in q.interiors]))   # buffer(0) drops most of a contour that folds over itself
            r = unary_union([x for x in getattr(r, "geoms", [r]) if x.geom_type in ("Polygon", "MultiPolygon")])
        except ValueError:
            r = q
        polys.append(r if not r.is_empty and r.area > q.area * 0.9 else q)
    return unary_union(polys)


def h_smooth_forms(st, op, oid):
    sigma = float(op.get("sigma", 3.0)); keep = float(op.get("keep_corner", 70.0)); only = set(op.get("ids") or []); skip = set(op.get("skip") or []); n = 0
    for name in op["layers"]:
        L = st.layer(name)
        for it in L.items:
            if it.get("kind") != "shape" or it.get("geom") is None or it["id"] in skip or (only and it["id"] not in only): continue
            new = smooth_geom(it["geom"], sigma, keep); old = it["geom"]
            it["pieces"] = [(new if g is old or g.equals(old) else g, c, o) for g, c, o in it["pieces"]]; it["geom"] = new; n += 1
        L.touch()
    st.op_info.update({"smoothed": n, "sigma": sigma})


def h_forms_to_flats(st, op, oid):
    import ink as INK
    regs = INK.regions_from_items(st, op["sources"])
    name = op.get("layer", "flats"); L = st.layer(name, required=False)
    if L is None:
        L = Layer(name, "fill"); st.layers.insert(min(st.index(n) for n in op["sources"]), L)
    L.items = []
    for r in regs:
        col = r["color"]
        L.items.append({"id": r["id"], "kind": "region", "name": r["name"], "spec": {"name": r["name"]},
                        "pieces": [(r["geom"], st.color(col), 1.0)] if col else [], "geom": r["geom"], "color": col, "centre": None,
                        "area": r["area"], "centroid": r["centroid"], "bbox": r["bbox"], "gap_closed": False, "full": r["full"]})
    L.meta = {"lineart": [], "report": {"regions": len(regs), "from": op["sources"]}, "forms": op["sources"]}; L.touch()
    for n in op["sources"]:
        S = st.layer(n); S.draft = True; S.export = False; S.visible = False; S.touch()
    st.op_info.update({"layer": name, "regions": [r["id"] for r in regs]})


def h_ink_forms(st, op, oid):
    import ink as INK, ops as OPS
    srcs = op["sources"]
    for n in srcs: st.layer(n)
    strokes = INK.ink_forms(st, srcs, op.get("outer"), op.get("inner"), op.get("light"), float(op.get("kick", 0.5)), float(op.get("kick_len", 6.0)))
    L = _layer(st, op.get("layer", "ink"))
    by = {}
    for s, iid in strokes: by.setdefault(iid, []).append(s)
    made = []
    for iid, ss in by.items():
        fill = next((it["spec"].get("fill") for Lx in st.layers for it in Lx.items if it["id"] == iid), None)
        lc = (op.get("colors") or {}).get(iid) or (op.get("colors") or {}).get((fill or "").split(".")[0]) or op.get("color", "ink")
        tags = {k: True for Lx in st.layers for it in Lx.items if it["id"] == iid   # flats regions share the id: any source carrying the tag counts
                for k in ("architecture", "geometric") if it["spec"].get(k)}
        sp = {"centreline": [{"points": s["points"], "widths": s["widths"]} for s in ss], "color": lc, "ink_forms": True, **tags}
        it = OPS.gen_stroke(st, sp, L, f"ink_{iid}")
        it["facing"] = [s["facing"] for s in ss]; it["sil"] = [s["sil"] for s in ss]
        _put(st, L, it); made.append(it["id"])
    st.op_info.update({"items": len(made), "runs": len(strokes), "kicks": sum(1 for s, _ in strokes if s["kind"] == "occluded_run") * 2})


def h_spot_blacks(st, op, oid):
    import fx as FX, colour as C, ops as OPS
    src = op.get("source", "flats"); light = op.get("light")
    forms = C.forms_of(st, src, op.get("regions"), op.get("forms"))
    blacks = FX.spot_blacks(forms, lambda G: C.light_at(st, light, G), float(op.get("amount", 0.24)), float(op.get("rim_gap", 0.8)),
                            float(op.get("min_area", 6.0)))
    L = OPS._clip_layer(st, dict(op, blend="normal"), op.get("layer", "blacks"), src)
    col = st.color(op.get("color", "ink"))
    pieces = [(g, col, 1.0) for _, g in blacks]
    OPS._add_pieces(st, L, op.get("id", "blacks"), pieces, op, "blacks"); L.meta["no_lint"] = True
    allb = unary_union([g for _, g in blacks]) if blacks else None
    dropped = 0
    if allb is not None:   # no detail inside the dark side (it goes to black)
        keep = set(op.get("keep", []))
        for n in op.get("drop_detail", []):
            Lx = st.layer(n)
            for it in Lx.items:
                if it["id"] in keep: continue
                new = [(g.difference(allb.buffer(-0.3)), c, o) for g, c, o in it["pieces"]]
                dropped += sum(1 for (g0, _, _), (g1, _, _) in zip(it["pieces"], new) if abs(g0.area - g1.area) > 0.05)
                it["pieces"] = new
            Lx.touch()
    st.op_info.update({"black_area": round(allb.area, 1) if allb is not None else 0, "shapes": len(blacks), "detail_trimmed": dropped})


def h_ghost(st, op, oid):
    import fx as FX, ops as OPS
    G = OPS.region_of(st, op["source"]) if op.get("source") else OPS.region_of(st, {"shape": op["shape"]})
    pieces, strokes = FX.ghost(G, st.color(op.get("color", "white")), st.color(op.get("line", "ink")), float(op.get("alpha", 0.45)),
                               float(op.get("breaks", 0.3)), op.get("fade_feet", True), float(op.get("core", 0.5)), float(op.get("halo", 6.0)),
                               st.color(op["halo_color"]) if op.get("halo_color") else None, int(op.get("seed", 3)), float(op.get("weight", st.weights["detail"])))
    L = _layer(st, op.get("layer", "ghost")); iid = op.get("id", "ghost")
    _put(st, L, {"id": iid, "kind": "ghost", "spec": op, "pieces": pieces, "centre": [s["points"] for s in strokes],
                 "widths": [s["widths"] for s in strokes], "geom": G, "ghost": True})
    st.op_info.update({"item": iid, "area": round(G.area, 1)})


def h_anomaly(st, op, oid):
    import fx as FX, ops as OPS, look as LK
    anchor = OPS.region_of(st, op["anchor"])
    pm = R.composite(st, st.frame)
    Lv = LK.lstar(R.flat_rgb(pm, (0.5, 0.5, 0.5))) / 100.0
    m = R.geom_mask(anchor, st) > 0.5
    if op.get("in_dark", True):
        whole = Lv[pm[..., 3] > 0.5] if (pm[..., 3] > 0.5).any() else Lv.ravel()
        q1 = float(np.percentile(whole, 25)); val = float(np.median(Lv[m])) if m.any() else 1.0
        st.op_info.update({"anchor_value": round(val, 3), "dark_quartile": round(q1, 3)})
        if val > q1 + 0.03:
            raise BadOp(f"anomaly anchor is not dark (median value {val:.2f} > darkest-quartile {q1:.2f}): a face on a lit wall is a sticker",
                        "put it in a window, doorway, drawer or under-furniture void that is actually dark")
    rng = np.random.default_rng(op.get("seed", 4))
    at = GS.pt(op["at"], st) if op.get("at") else (anchor.centroid.x, anchor.centroid.y)
    shapes, holes = FX.anomaly_shapes(op.get("kind", "eyes"), at, float(op.get("size", 20)), rng)
    base = float(np.median(Lv[m])) if m.any() else 0.2
    # visibility = value delta against the anchor: lighten the anchor colour by that much
    col = st.color(op.get("color", "white"))
    vis = float(op.get("visibility", 0.15))
    opa = min(1.0, vis / max(0.05, (LK.lstar(np.array(pen._hex(col)))[()] / 100.0 - base)))
    pieces = [(g.intersection(anchor), col, max(0.05, opa)) for g in shapes]
    L = _layer(st, op.get("layer", "anomaly")); iid = op.get("id") or st.new_item_id("anomaly")
    _put(st, L, {"id": iid, "kind": "anomaly", "spec": op, "pieces": pieces, "centre": None, "geom": unary_union(shapes).intersection(anchor),
                 "anomaly": True, "visibility": vis})
    st.op_info.update({"item": iid, "opacity": round(opa, 3)})


def h_fog(st, op, oid):
    import fx as FX, ops as OPS
    reg = OPS.region_of(st, op["region"]) if op.get("region") else Polygon([(0, 0), (st.w, 0), (st.w, st.h), (0, st.h)])
    bands = FX.fog_bands(reg, int(op.get("levels", 3)), float(op.get("density", 0.6)), float(op.get("scale", 6.0)), int(op.get("seed", 2)))
    col = st.color(op.get("color", "white")); o = float(op.get("opacity", 0.35))
    pieces = [(g, col, o / max(1, len(bands)) * 1.3) for g, lv in bands]
    L = _layer(st, op.get("layer", "fog")); iid = op.get("id") or st.new_item_id("fog")
    _put(st, L, {"id": iid, "kind": "fog", "spec": op, "pieces": pieces, "centre": None, "geom": None})
    st.op_info.update({"item": iid, "bands": len(bands)})


def _fx_strokes(st, op, lines, iid, layer, taper="trailing"):
    import ops as OPS
    strokes = []
    for pts, w in lines:
        dense, _ = pen.resample([tuple(p) for p in pts], 0.8); C = np.asarray(dense); u = np.linspace(0, 1, len(C))
        if taper == "focus":   # measured: focus lines thicken outward x1.2-1.4 along their body (DATA/ink_fx_horror), with a pointed inner tip
            prof = w * (1 / 1.3 + (1 - 1 / 1.3) * (1 - u)) * np.clip((1 - u) / 0.1, 0.08, 1.0)
        else: prof = w * (1 - 0.92 * u ** 1.2) if taper == "trailing" else w * (0.08 + 0.92 * np.sin(np.pi * u) ** 0.6)
        strokes.append({"points": C.tolist(), "widths": prof.tolist()})
    L = _layer(st, layer)
    _put(st, L, OPS.gen_stroke(st, {"centreline": strokes, "color": op.get("color", "ink")}, L, iid))
    return len(strokes)


def h_speedlines(st, op, oid):
    import fx as FX, ops as OPS
    reg = OPS.region_of(st, op["region"]) if op.get("region") else Polygon([(0, 0), (st.w, 0), (st.w, st.h), (0, st.h)])
    ko = OPS.region_of(st, op["keep_out"]) if op.get("keep_out") else None
    rng = np.random.default_rng(op.get("seed", 3)); g = op.get("groups", [[3, 8], [1.5, 3.0]])
    lines = FX.speedlines(reg, float(op.get("angle", 0)), int(op.get("count", 60)), rng, tuple(op.get("length", [0.25, 0.8])),
                          (tuple(g[0]), tuple(g[1])), tuple(op.get("weight", [0.6, 2.2])), ko, float(op.get("keep_out_margin", 6)))
    n = _fx_strokes(st, op, lines, op.get("id") or st.new_item_id("speedlines"), op.get("layer", "fx"))
    st.op_info["lines"] = n


def h_focuslines(st, op, oid):
    import fx as FX
    rng = np.random.default_rng(op.get("seed", 9)); g = op.get("groups", [[2, 6], [1.0, 2.5]])
    c = GS.pt(op["center"], st)
    diag = math.hypot(st.w, st.h); inner0 = (0.15 if op.get("mood") == "horror" else 0.27) * diag   # measured empty centre (DATA/ink_fx_horror)
    lines = FX.focuslines(c, float(op.get("inner", inner0)), float(op.get("outer", max(st.w, st.h))), int(op.get("count", 120)), rng,
                          float(op.get("jitter", 0.25)), int(op.get("spikes", 0)), float(op.get("spike_h", 0.3)), (tuple(g[0]), tuple(g[1])),
                          tuple(op.get("weight", [0.5, 3.5])))
    if op.get("wedge", 0) > 0:   # filled black wedges between pairs of lines (black flash)
        import ops as OPS
        ws = []
        for k in range(0, len(lines) - 1, 2):
            (a, _, a0), (b, _, b0) = lines[k][0], lines[k + 1][0]
            ws.append(Polygon([a, b, b0, a0]).buffer(0))
        L = _layer(st, op.get("layer", "fx"))
        _put(st, L, {"id": (op.get("id") or "focus") + "_wedges", "kind": "fx", "spec": op,
                     "pieces": [(unary_union(ws), st.color(op.get("color", "ink")), float(op["wedge"]))], "centre": None, "geom": None})
    n = _fx_strokes(st, op, [(l[0], l[1]) for l in lines], op.get("id") or st.new_item_id("focuslines"), op.get("layer", "fx"), "focus")
    st.op_info.update({"lines": n, "inner": op.get("inner", inner0)})
    if not hasattr(st, "fx_centers"): st.fx_centers = []
    st.fx_centers.append({"c": c, "inner": float(op.get("inner", inner0)), "item": op.get("id")})


def h_burst(st, op, oid):
    import fx as FX, ops as OPS
    rng = np.random.default_rng(op.get("seed", 4)); r = op.get("r", [30, 70])
    g = FX.burst(GS.pt(op["at"], st), (float(r[0]), float(r[1])), int(op.get("spikes", 11)), rng, float(op.get("spike_jitter", 0.35)))
    L = _layer(st, op.get("layer", "fx")); iid = op.get("id") or st.new_item_id("burst")
    w = st.weights.get(op.get("line", "outer"), 3.0) if isinstance(op.get("line", "outer"), str) else float(op["line"])
    pieces = [(g, st.color(op.get("fill", "white")), 1.0), (pen.ink_outline(g, w, st.light), st.color("ink"), 1.0)]
    _put(st, L, {"id": iid, "kind": "fx", "spec": op, "pieces": pieces, "centre": [list(g.exterior.coords)], "geom": g})


def h_vignette(st, op, oid):
    """quantised darkness falling off toward the frame edges / away from a light (hand-drawn value steps, not airbrush)"""
    from shapely.geometry import box
    c = GS.pt(op.get("center", [st.w / 2, st.h / 2]), st); steps = int(op.get("steps", 4)); col = st.color(op.get("color", "ink"))
    frame = box(0, 0, st.w, st.h); R0 = float(op.get("r", max(st.w, st.h) * 0.45)); sq = float(op.get("squash", st.h / st.w))
    pieces = []
    for k in range(steps):
        r = R0 * (1 + k * float(op.get("spread", 0.22)))
        inner = pen.ellipse(c[0], c[1], r, r * sq, wobble=r * 0.02, seed=k)
        pieces.append((frame.difference(inner), col, float(op.get("strength", 0.6)) / steps))
    L = _layer(st, op.get("layer", "vignette")); iid = op.get("id") or "vignette"
    _put(st, L, {"id": iid, "kind": "fx", "spec": op, "pieces": pieces, "centre": None, "geom": None})


def _hand_point(J, meta, side):
    """centre of a gripping hand: a little past the wrist along the forearm"""
    wr, el = np.asarray(J[f"wr_{side}"]), np.asarray(J[f"el_{side}"]); u = (wr - el) / (np.hypot(*(wr - el)) or 1)
    return wr + u * 0.24 * meta["hu"]


def h_weapon(st, op, oid):
    import weapons as WP, ops as OPS
    spec = dict(op); hands = []
    if op.get("attach"):   # the axis goes THROUGH the gripping hands at the declared fractions
        at = op["attach"]; F = _fig(st, at["figure"]); J, meta = F["joints"], F["meta"]
        gs = at["grips"]
        if len(gs) >= 2:
            p0, p1 = _hand_point(J, meta, gs[0]["hand"]), _hand_point(J, meta, gs[1]["hand"]); f0, f1 = gs[0]["at"], gs[1]["at"]
            u = (p1 - p0) / np.hypot(*(p1 - p0)); Lt = np.hypot(*(p1 - p0)) / (f1 - f0)
            a = p0 - u * Lt * f0; spec["axis"] = [a.tolist(), (a + u * Lt).tolist()]
        else:
            p0 = _hand_point(J, meta, gs[0]["hand"]); u = np.array([math.cos(math.radians(at["dir"])), math.sin(math.radians(at["dir"]))])
            Lt = float(at["length"]); a = p0 - u * Lt * gs[0]["at"]; spec["axis"] = [a.tolist(), (a + u * Lt).tolist()]
        hands = [(g["hand"], g["at"]) for g in gs]
    spec["axis"] = [GS.pt(p, st) for p in spec["axis"]]
    W = WP.build(spec); a, u, n, L = W["frame"]; a, u, n = np.asarray(a), np.asarray(u), np.asarray(n)
    L_ = _layer(st, op.get("layer", "weapon")); wid = op.get("id", "weapon"); rng = np.random.default_rng(op.get("seed", 5))
    light = np.asarray(pen.unit(st.light))
    for pp in W["parts"]:
        col = pp["spec"].get("color") or WP.MATERIALS.get(pp["material"] or "", {}).get("base") or "ink"
        _put(st, L_, _shape_item(st, f"{wid}_{pp['name']}", pp["geom"], col, {"weapon": wid, "part": pp["kind"]}))
        pcs = [(g, st.color(c), o) for g, c, o in WP.shade_material(pp, W["frame"], light, col, pp["material"], rng) if not g.is_empty]
        if pp.get("wrap"):
            wl = WP.wrap_lines(pp, W["frame"], pp["wrap"])
            for ln in wl:
                C = np.asarray(ln); pcs.append((LineString(C).buffer(max(0.35, pp["hw"] * 0.16)).intersection(pp["geom"]), st.color(f"{col}.deep"), 0.9))
                pcs.append((LineString(C + n * pp["hw"] * 0.08).buffer(max(0.2, pp["hw"] * 0.06)).intersection(pp["geom"]), st.color(f"{col}.light"), 0.8))
        _put(st, _layer(st, op.get("detail_layer", "weapon_detail")), {"id": f"{wid}_{pp['name']}_mat", "kind": "material", "spec": {"weapon": wid},
                                                                       "pieces": pcs, "centre": None, "geom": None})
    for k, bnd in enumerate(W["bands"]):
        bc = op.get("band_color", "brass")
        _put(st, L_, _shape_item(st, f"{wid}_band{k}", bnd, bc, {"weapon": wid, "part": "band"}))
    D = _layer(st, op.get("detail_layer", "weapon_detail")); Wt = st.weights
    lines = []
    for ln in W["lines"]["bevel"] + W["lines"]["fuller"]:
        dense, _ = pen.resample([tuple(p) for p in ln], 0.6); C = np.asarray(dense); uu = np.linspace(0, 1, len(C))
        lines.append({"points": C.tolist(), "widths": (Wt["hair"] * (0.3 + 0.9 * np.sin(np.pi * uu) ** 0.5)).tolist()})
    if lines: _put(st, D, OPS.gen_stroke(st, {"centreline": lines, "color": "ink"}, D, f"{wid}_bevel"))
    edges = []
    for ln in W["lines"]["edge"]:
        dense, _ = pen.resample([tuple(p) for p in ln], 0.6); C = np.asarray(dense)
        edges.append({"points": C.tolist(), "widths": [op.get("edge_w", Wt["hair"] * 1.3)] * len(C)})
    if edges: _put(st, D, OPS.gen_stroke(st, {"centreline": edges, "color": op.get("edge_color", "steel.highlight")}, D, f"{wid}_edge"))
    if not hasattr(st, "weapons"): st.weapons = {}
    st.weapons[wid] = {"parts": [{k: v for k, v in p.items() if k in ("name", "kind", "s0", "s1", "hw", "material")} for p in W["parts"]],
                       "frame": W["frame"], "layer": L_.name, "hands": [], "geom": unary_union([p["geom"] for p in W["parts"]]),
                       "edge": bool(edges), "edge_w": op.get("edge_w", Wt["hair"] * 1.3), "edge_color": op.get("edge_color", "steel.highlight"),
                       "blade_color": next((p["spec"].get("color") or WP.MATERIALS.get(p["material"] or "", {}).get("base") for p in W["parts"] if p["kind"] == "blade"), None)}
    if hands and op.get("hand_layers", True):   # back of the hand BEHIND the handle, fingers + thumb IN FRONT
        F = _fig(st, op["attach"]["figure"]); J, meta = F["joints"], F["meta"]; import figure as FG
        lb = op.get("hand_back_layer", "hand_back"); lf = op.get("hand_front_layer", "hand_front")
        if st.layer(lb, required=False) is None: OPS.place(st, Layer(lb, "vector"), {"below": L_.name})
        if st.layer(lf, required=False) is None: OPS.place(st, Layer(lf, "vector"), {"above": D.name})
        for side, f in hands:
            c = _hand_point(J, meta, side); sd = 1 if side == op.get("thumb_side_hand", "n") else -1
            hand_L = FG.STYLES[meta["style"]]["hand"] * meta["hu"] * (FG.BUILDS[meta["build"]]["limb"] / 0.74 if meta["style"] == "chibi" else 1.0)
            if st.engine_level >= 2:     # level 2: a real curled 3D hand; the paddle stays only for older documents
                back, front, thumb, hl = WP.grip_hand3d(c, np.asarray(u), hand_L, side="r" if sd * op.get("palm_side", 1) > 0 else "l", back=(0, 0, -1))
            else:
                back, front, thumb, hl = WP.grip_hand(c, np.asarray(u), meta["hu"], sd * op.get("palm_side", 1), FG.BUILDS[meta["build"]]["limb"], L=hand_L, detail=True)
            sk = op.get("hand_fill", "skin")
            if op.get("hand_detail", True):   # finger separations + PIP/DIP creases: readable segments (drawn as line art above the fingers)
                HL = st.layer("hand_ink", required=False)
                if HL is None: HL = Layer("hand_ink", "vector"); HL.meta["no_lint"] = True; st.layers.append(HL)   # fine anatomy lines are not contours
                cl = [{"points": [list(p) for p in ln], "widths": [Wt["hair"] * 0.9] * len(ln)} for ln in hl if len(ln) >= 2]
                if cl: _put(st, HL, OPS.gen_stroke(st, {"centreline": cl, "anatomy": True, "color": op.get("hand_line_color", "skinline" if "skinline" in st.palette else "ink")}, HL, f"{wid}_hand_{side}_detail"))
            _put(st, st.layer(lb), _shape_item(st, f"{wid}_hand_{side}_back", back, sk, {"weapon": wid}))
            _put(st, st.layer(lf), _shape_item(st, f"{wid}_hand_{side}_fingers", front, sk, {"weapon": wid}))
            _put(st, st.layer(lf), _shape_item(st, f"{wid}_hand_{side}_thumb", thumb, sk, {"weapon": wid}))
            st.weapons[wid]["hands"].append({"side": side, "at": f, "c": c.tolist(), "hand_len": FG.STYLES[meta["style"]]["hand"] * meta["hu"],
                                             "front_layer": lf, "back_layer": lb})
            cover = unary_union([front, thumb]).buffer(0.2)   # the fingers are IN FRONT: no grip wrap / shine painted over them
            for it in D.items:
                if it.get("spec", {}).get("weapon") == wid and it["kind"] == "material":
                    it["pieces"] = [(g.difference(cover), c_, o_) for g, c_, o_ in it["pieces"]]
            D.touch()
    if op.get("cover"):   # polygons of whatever is drawn IN FRONT of the weapon (fingers from 3D reference): no wrap or shine over them
        from shapely.geometry import Polygon
        cover = unary_union([Polygon(q).buffer(0) for q in op["cover"]]).buffer(0.2)
        for it in D.items:
            if it.get("spec", {}).get("weapon") == wid and it["kind"] == "material":
                it["pieces"] = [(g.difference(cover), c_, o_) for g, c_, o_ in it["pieces"]]
        D.touch()
    st.op_info.update({"weapon": wid, "axis": [[round(v, 1) for v in p] for p in spec["axis"]], "length": round(L, 1),
                       "parts": [(p["name"], round(p["s1"] - p["s0"], 1)) for p in W["parts"]]})


def h_armor_plate(st, op, oid):
    import weapons as WP, ops as OPS
    lames = WP.armor_plate(GS.pt(op["center"], st), float(op["half_w"]), int(op.get("n", 4)), float(op["lame_h"]), float(op.get("overlap", 0.25)),
                           float(op.get("curve", 0.25)), op.get("direction", "down"))
    L = _layer(st, op.get("layer", "armor")); iid = op.get("id", "armor"); rims = []; rivets = []
    for k, (g, rim) in enumerate(lames):
        _put(st, L, _shape_item(st, f"{iid}_lame{k}", g, op.get("fill", "steel"), {"armor": iid}))
        rims.append({"points": [list(p) for p in rim], "widths": [st.weights["hair"]] * len(rim)})
        if op.get("rivets", True):
            for x in (rim[1], rim[-2]): rivets.append(pen.ellipse(x[0], x[1] - op["lame_h"] * 0.35, max(0.8, op["lame_h"] * 0.08)))
    D = _layer(st, op.get("detail_layer", "armor_detail"))
    _put(st, D, OPS.gen_stroke(st, {"centreline": rims, "color": op.get("rim_color", "steel.highlight")}, D, f"{iid}_rims"))
    if rivets: _put(st, D, {"id": f"{iid}_rivets", "kind": "material", "spec": {}, "pieces": [(unary_union(rivets), st.color(op.get("rivet_color", "brass")), 1.0)], "centre": None, "geom": None})
    st.op_info["lames"] = len(lames)


STYLE_PRESETS = {   # whole-look presets: line weights, default figure/face style, cel recipe
    # book ink ratio (DATA/ink_fx_horror, finished figures): outline : interior : detail = 1 : 0.73 : 0.44. The anime preset stays thinner BY CHOICE (Mitch's direction).
    "book": {"weights": {"outer": 3.0, "inner": 2.2, "detail": 1.32, "hair": 0.8}},
    "anime": {"weights": {"outer": 1.9, "inner": 1.15, "detail": 0.8, "hair": 0.5}, "figure": {"style": "anime", "build": "anime_heroine"},
              "face": {"style": "anime", "type": "anime_fierce"}, "cel": {"levels": [0.32], "accent": [0.32, 0.1]}, "rim": {"width": 0.03, "opacity": 0.45},
              "line_colors": {"skin": "#6b3a2e"}},
}


def h_style(st, op, oid):
    P_ = STYLE_PRESETS.get(op["name"])
    if P_ is None: raise BadOp(f"unknown style preset '{op['name']}'", f"one of {', '.join(STYLE_PRESETS)}")
    st.weights.update(P_["weights"])
    if not hasattr(st, "style_preset"): st.style_preset = {}
    st.style_preset = P_; st.op_info["preset"] = P_


def h_construct_head(st, op, oid):
    """the book's head construction as a guide layer + named anchors (@head.NAME.eye_l.inner, .nose_tip, .mouth_l, .chin ...)"""
    import construct as CN, figure as FG
    T = CN.load_templates()["head"]; name = op.get("name", "head")
    spec = {"style": op.get("style", "anime"), "type": op.get("type", "heroine"), "tilt": op.get("tilt", 0), "roll": op.get("roll", 0),
            "ratio_system": op.get("ratio_system", "measured"), "divisions": op.get("divisions", []), "book": op.get("book")}
    spec["turn"] = op["turn"] if op.get("turn") is not None else T["views"].get(op.get("view", "front"), 0)
    if op.get("figure"):
        F = _fig(st, op["figure"]); spec["at"] = F["joints"]["head_c"]; spec["h"] = F["meta"]["hu"] * float(op.get("scale", 1.0))
        spec["roll"] = op.get("roll", F["meta"]["angles"]["head"] + 90)
    if op.get("at") is not None: spec["at"] = GS.pt(op["at"], st)
    if op.get("h") is not None: spec["h"] = float(op["h"])
    if "at" not in spec or "h" not in spec: raise BadOp("construct_head needs `figure` or `at` + `h`", "give the doll name or a centre and head height")
    spec["at"] = tuple(map(float, spec["at"])); used = {}
    if op.get("figure"):
        spec["figure"] = op["figure"]; Y_ = _fig(st, op["figure"])["meta"].get("yaw")
        if Y_ and op.get("turn") is None and op.get("view") is None: spec["turn"] = Y_["head"]   # the head template follows the head segment's yaw
    if op.get("head_scale"):   # documented style option: a slightly larger anime head for appeal (moves away from the measured head count)
        spec["h"] *= float(op["head_scale"]); used["style.head_scale"] = {"value": op["head_scale"], "source": "style_option", "cites": ["appeal choice, not measured"]}
    pieces, A, geom = CN.construct_head(spec, used)
    L = _guide_layer(st, op.get("layer", f"construct_{name}_head"))
    _put(st, L, {"id": f"construct_head_{name}", "kind": "guide", "spec": op, "pieces": pieces, "centre": None, "geom": None})
    for k, v in A.items(): st.anchors[f"head.{name}.{k}"] = v
    if not hasattr(st, "constructs"): st.constructs = {}
    st.constructs[f"head.{name}"] = {"spec": spec, "anchors": A, "geom": geom, "used": used}
    st.op_info.update({"anchors": len(A), "geom": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in geom.items()}, "estimated": sorted(used)})


def _guide_layer(st, name):
    import ops as OPS
    L = OPS.ensure_layer(st, name, "guide"); L.draft = True; return L


def h_construct_body(st, op, oid):
    """box man -> robot -> masses -> landmarks from the doll, one guide layer per step, anchors @body.NAME.*"""
    import construct as CN
    F = _fig(st, op["figure"]); name = op.get("name", op["figure"]); used = {}
    steps, A, style = CN.construct_body(F, {"style": op.get("style"), "eye_level_y": op.get("eye_level_y")}, used)
    for stp, pieces in steps.items():
        if op.get("steps") and stp not in op["steps"]: continue
        L = _guide_layer(st, f"construct_{name}_{stp}")
        _put(st, L, {"id": f"construct_{name}_{stp}", "kind": "guide", "spec": op, "pieces": pieces, "centre": None, "geom": None})
    for k, v in A.items(): st.anchors[f"body.{name}.{k}"] = v
    if not hasattr(st, "constructs"): st.constructs = {}
    rs = {"ratio_system": op.get("ratio_system", "measured"), "divisions": op.get("divisions", [])}
    st.constructs[f"body.{name}"] = {"figure": op["figure"], "style": style, "anchors": A, "used": used, "rs": rs}
    p, rep = CN.proportion_check(F, style, used, rs)
    st.op_info.update({"anchors": len(A), "style": style, "proportions": rep, "problems": [x["detail"] for x in p]})


def _con_register(st, fam, name, pieces, A, used, probs=None, extra=None):
    L = _guide_layer(st, f"construct_{name}_{fam}")
    _put(st, L, {"id": f"construct_{fam}_{name}", "kind": "guide", "spec": {}, "pieces": pieces, "centre": None, "geom": None})
    for k, v in A.items(): st.anchors[f"{fam}.{name}.{k}"] = (float(v[0]), float(v[1]))
    if not hasattr(st, "constructs"): st.constructs = {}
    st.constructs[f"{fam}.{name}"] = dict({"anchors": A, "used": used, "probs": probs or []}, **(extra or {}))


def _fill_item(st, op, iid, g, fill, layer_default):
    if not op.get("fill") and not fill: return
    L = _layer(st, op.get("layer", layer_default)); _put(st, L, _shape_item(st, iid, g, op.get("fill", fill), {"construct": True}))


def h_construct_hand(st, op, oid):
    """hand template: palm box -> finger segments (measured lengths, phalanx split) -> pose curls; anchors @hand.NAME.*"""
    import construct2 as C2, figure as FG
    name = op.get("name", "hand"); used = {}
    hu = None
    if op.get("figure"):
        F = _fig(st, op["figure"]); hu = F["meta"]["hu"]; s = op.get("side", "n"); wr = F["joints"][f"wr_{s}"]
        el = np.asarray(F["joints"][f"el_{s}"]); dirn = math.degrees(math.atan2(*(np.asarray(wr) - el)[::-1]))
        L = op.get("L") or C2.T("hand")["size"]["L_hu"].get("anime" if F["meta"]["style"] == "anime" else "real", 0.7) * hu
    else:
        wr = GS.pt(op["at"], st); dirn = float(op.get("angle", 90)); L = float(op["L"]); hu = op.get("hu")
    pieces, shape, A, rep = C2.build_hand(wr, op.get("angle", dirn), L, op.get("pose", "relaxed"), op.get("thumb_side", 1), op.get("sex", "f"), used)
    _fill_item(st, op, op.get("id", f"hand_{name}"), shape, None, "hands")
    _con_register(st, "hand", name, pieces, A, used, C2.hand_checks(rep, hu, op.get("style", "anime"), used), {"report": rep})
    st.op_info.update({"anchors": len(A), "report": rep})


def h_construct_foot(st, op, oid):
    import construct2 as C2
    name = op.get("name", "foot"); used = {}
    if op.get("figure"):
        F = _fig(st, op["figure"]); s = op.get("side", "n"); an, toe = F["joints"][f"an_{s}"], F["joints"][f"toe_{s}"]
        ang = math.degrees(math.atan2(toe[1] - an[1], toe[0] - an[0])); ang = 0 if abs(ang) < 90 else 180
        Fl = C2.T("foot")["F_hu"].get(op.get("type", "heroine"), 0.82) * F["meta"]["hu"]
    else: an = GS.pt(op["at"], st); ang = float(op.get("angle", 0)); Fl = float(op["F"])
    pieces, shape, A, rep = C2.build_foot(an, op.get("angle", ang), Fl)
    _fill_item(st, op, op.get("id", f"foot_{name}"), shape, None, "feet")
    _con_register(st, "foot", name, pieces, A, used, [], {"report": rep})


def h_construct_garment(st, op, oid):
    """garment from doll anchors (G1-G10 subset: top, coat, skirt, trousers, belt, wrap) + fold engine lines"""
    import construct2 as C2
    F = _fig(st, op["figure"]); name = op.get("name", op.get("type", "garment")); used = {}
    pieces, shape, folds, A, rep = C2.build_garment(F, op.get("type", "top"), used, op.get("ease"), op.get("length"), eye_level_y=op.get("eye_level_y"))
    _fill_item(st, op, op.get("id", f"garment_{name}"), shape, None, "costume")
    if folds and op.get("fold_layer", "folds"):
        D = _layer(st, op.get("fold_layer", "folds"))
        cl = [{"points": [list(p) for p in f], "widths": list(np.interp(np.linspace(0, 1, len(f)), [0, 0.4, 1], [st.weights["detail"] * 0.3, st.weights["detail"], 0.1]))} for f in folds if len(f) > 1]
        if cl: _put(st, D, OPS_gen(st, {"centreline": cl, "color": op.get("fold_color", "ink")}, D, f"{op.get('id', 'garment_' + name)}_folds"))
    _con_register(st, "garment", name, pieces, A, used, C2.garment_checks(rep, used), {"report": rep})
    st.op_info.update({"report": rep})


def OPS_gen(st, spec, L, iid):
    import ops as OPS
    return OPS.gen_stroke(st, spec, L, iid)


def h_construct_prop(st, op, oid):
    """prop template: axial types build a `weapon` (parts on one axis, measured fractions); lantern/candlestick/book build shapes"""
    import construct2 as C2
    kind = op["type"]; name = op.get("name", kind); used = {}
    if kind in ("lantern", "candlestick", "book"):
        pieces, S, A, rep = C2.build_prop_shape(kind, GS.pt(op["at"], st), float(op["size"]), used)
        if op.get("fill", True):
            L = _layer(st, op.get("layer", "props"))
            for k, g in S.items(): _put(st, L, _shape_item(st, f"{name}_{k}", g, (op.get("colors") or {}).get(k, op.get("color", "brass")), {"prop": name}))
        _con_register(st, "prop", name, pieces, A, used, C2.prop_checks(kind, rep, used), {"report": rep}); return
    parts, rep = C2.prop_parts(kind, op.get("variant", "historical"), used)
    for p in parts:
        p["color"] = (op.get("colors") or {}).get(p["part"], {"brass": "brass", "leather_wrap": "leather", "steel": "steel", "wood_haft": "wood"}.get(p["material"], "steel"))
        if p["color"] not in st.palette: p["color"] = op.get("color", "ink"); p["material"] = None
    a = np.asarray(GS.pt(op["at"], st), float); d = np.asarray(C2._u(float(op.get("angle", -90)))); Lt = float(op["length"])
    wop = {"op": "weapon", "id": op.get("id", name), "layer": op.get("layer", "props"), "detail_layer": op.get("detail_layer", "props_detail"),
           "axis": [a.tolist(), (a + d * Lt).tolist()], "parts": [dict(p, len=p["len"]) for p in parts], "band_color": op.get("band_color", "brass" if "brass" in st.palette else "ink")}
    if "brass" not in st.palette: wop["band_color"] = op.get("color", "ink")
    h_weapon(st, wop, oid)
    s0 = 0.0; ticks, A = [], {}
    for p in parts:
        q = a + d * s0 * Lt; A[f"{p['part']}_start"] = tuple(q); s0 += p["len"]; ticks.append(q)
    A["tip"] = tuple(a + d * Lt); nrm = np.array([-d[1], d[0]])
    pieces = [C2._line([a, a + d * Lt], 0.5, C2.COL["axis"])] + [C2._line([t_ - nrm * 4, t_ + nrm * 4], 0.5, C2.COL["guide"]) for t_ in ticks]
    _con_register(st, "prop", name, pieces, A, used, C2.prop_checks(kind, rep, used), {"report": rep})


def h_construct_effect(st, op, oid):
    """effect template with anti-stamp rules: sparkle, debris, lightning, fire, water, wind, aura (speedlines/focuslines/burst/fog: own ops)"""
    import construct2 as C2
    kind = op["type"]; name = op.get("name", kind); used = {}; rng = np.random.default_rng(op.get("seed", 7))
    strokes, fills, rep = C2.build_effect(kind, GS.pt(op["at"], st), float(op.get("size", 40)), rng, used)
    L = _layer(st, op.get("layer", "fx")); iid = op.get("id", f"fx_{name}")
    if fills:
        _put(st, L, {"id": iid + "_fill", "kind": "material", "spec": {"effect": kind}, "pieces": [(g, st.color(op.get("color", "white")), op.get("opacity", 1.0)) for g in fills], "centre": None, "geom": None})
        if op.get("outline", True):
            _put(st, L, {"id": iid + "_line", "kind": "material", "spec": {"effect": kind}, "pieces": [(g.exterior.buffer(st.weights["detail"] * 0.35) if g.geom_type == "Polygon" else g.boundary.buffer(0.3), st.color(op.get("line", "ink")), 1.0) for g in fills], "centre": None, "geom": None})
    if strokes:
        _put(st, L, OPS_gen(st, {"centreline": strokes, "color": op.get("line", "ink"), "effect": kind}, L, iid + "_strokes"))
    _con_register(st, "effect", name, [], {"centre": GS.pt(op["at"], st)}, used, C2.stamp_check(rep, kind), {"report": rep})


def h_construct_horror(st, op, oid):
    """horror templates: eye_glow, distort (elongate / misplace a source shape); ghost / under_light / room / anomaly map to their ops with template defaults"""
    import construct2 as C2, ops as OPS
    kind = op["type"]; name = op.get("name", kind); used = {}; Ht = C2.T("horror")
    if kind == "eye_glow":
        pcs, rep = C2.build_eye_glow(GS.pt(op["at"], st), float(op["head_w"]), used)
        col = st.color(op.get("color", "white")); glow = st.color(op.get("glow", op.get("color", "white")))
        L = _layer(st, op.get("layer", "fx"))
        _put(st, L, {"id": op.get("id", f"eyes_{name}"), "kind": "glow", "spec": {}, "pieces": [(g, glow if k > 0 else col, 0.35 * k + (1.0 if k == 0 else 0)) for g, k in pcs], "centre": None, "geom": None})
    elif kind == "distort":
        g = OPS.region_of(st, op["source"]); g2 = C2.distort(g, op.get("operator", "elongate"), used)
        _put(st, _layer(st, op.get("layer", "creature")), _shape_item(st, op.get("id", f"distort_{name}"), g2, op.get("fill", "ink"), {"horror": kind})); rep = {"operator": op.get("operator", "elongate")}
    elif kind in ("ghost", "anomaly", "room"):
        d = Ht[{"ghost": "ghost", "anomaly": "anomaly", "room": "room"}[kind]]
        sub = dict({k: v for k, v in op.items() if k not in ("op", "type", "name")})
        if kind == "ghost":
            sub.setdefault("alpha", C2.val(d["alpha"], used, "horror.ghost.alpha")); sub.setdefault("breaks", d["outline_breaks"]); sub.setdefault("halo", d["halo"]); h_ghost(st, dict(sub, op="ghost"), oid)
        elif kind == "anomaly": h_anomaly(st, dict(sub, op="anomaly"), oid)
        else:
            sub.setdefault("steps", int(C2.val(d["falloff_bands"], used, "horror.room.bands") + 0.5)); h_vignette(st, dict(sub, op="vignette"), oid)
        rep = {"mapped_to": kind}
    else:
        raise BadOp(f"unknown horror template '{kind}'", "eye_glow, distort, ghost, anomaly, room (under_light: shade with light preset horror_under)")
    _con_register(st, "horror", name, [], {}, used, [], {"report": rep})


def h_construct_scene(st, op, oid):
    """scene templates: perspective (1/2 point) with the horizon from the camera mood, room build, focal points, values plan"""
    import construct2 as C2
    kind = op.get("kind", "perspective"); name = op.get("name", kind); used = {}
    pieces, A, rep = C2.build_scene(kind, st.w, st.h, op.get("camera", "eye"), int(op.get("points", 1)), used, eye_horizon=.59 if st.engine_level >= 2 else None)     # level 2: the eye camera's horizon matches perspective.Camera's normal 0.59
    if kind == "values":
        st.plan = {"values": {"light": rep["values"]["light"], "half": rep["values"]["half"], "dark": rep["values"]["dark"]}, "focal": op.get("focal"), "notes": "scene values template"}
    if kind in ("perspective", "room") and op.get("ruler", True):
        st.rulers[f"{name}"] = {"kind": "perspective", "vps": [list(A[k]) for k in sorted(A) if k.startswith("vp")]}
    _con_register(st, "scene", name, pieces, A, used, C2.camera_check(rep, op.get("camera", "eye")), {"report": rep})
    st.op_info.update({"report": rep, "anchors": sorted(A)})


def h_anatomy(st, op, oid):
    """facing cues drawn from each segment's yaw: front (navel, sternum, collarbones, hip bones, kneecaps) or back (spine, shoulder blades, glutes, back of knee).
    {"figure", "layer": "anatomy", "parts": [...], "color"}; each part is only drawn on a segment that faces the right way."""
    import figure as FG, ops as OPS
    F = _fig(st, op["figure"]); J = {k: np.asarray(v, float) for k, v in F["joints"].items()}; meta = F["meta"]; hu = meta["hu"]; bd = FG.BUILDS[meta["build"]]; Y = meta.get("yaw") or {k: 0.0 for k in FG.SEGMENTS}
    want = set(op.get("parts") or ("navel", "sternum", "collarbones", "hip_bones", "kneecaps", "spine", "shoulder_blades", "glutes"))
    L = _layer(st, op.get("layer", "anatomy")); W = st.weights["detail"]; col = op.get("color", "ink"); made = []
    def stroke(name, pts, w0=0.15, w1=1.0, w2=0.1):
        dense, _ = pen.resample([tuple(p) for p in pen.catmull_rom([tuple(p) for p in pts], samples=8, tension=0.5)] if len(pts) > 2 else [tuple(p) for p in pts], 0.5)
        u = np.linspace(0, 1, len(dense)); c = {"points": np.asarray(dense).tolist(), "widths": (W * np.interp(u, [0, 0.5, 1], [w0, w1, w2])).tolist()}
        _put(st, L, OPS.gen_stroke(st, {"centreline": [c], "color": col, "anatomy": True}, L, f"{op.get('id', 'anat')}_{name}")); made.append(name)
    dn = (J["pelvis"] - J["neck"]) / (np.hypot(*(J["pelvis"] - J["neck"])) or 1); ax = np.array([-dn[1], dn[0]]); ax = ax if ax[0] > 0 else -ax
    cy = math.sin(math.radians(Y["chest"])); py = math.sin(math.radians(Y["pelvis"]))
    if FG.is_front(Y["chest"]):
        c_ = J["neck"] + ax * cy * bd["rib"] * hu * 0.7
        if "navel" in want:
            nv = J["waist"] + (J["pelvis"] - J["waist"]) * 0.3 + ax * (cy + py) / 2 * bd["waist"] * hu * 0.7
            stroke("navel", [nv - dn * 0.05 * hu, nv, nv + dn * 0.05 * hu], 0.3, 0.8, 0.3); _cue(F, "chest", "navel", "front")
        if "sternum" in want:
            stroke("sternum", [c_ + dn * 0.45 * hu, c_ + dn * 0.8 * hu], 0.1, 0.7, 0.1); _cue(F, "chest", "sternum", "front")
        if "collarbones" in want:
            for s_ in ("n", "f"):
                stroke(f"clav_{s_}", [c_ + dn * 0.06 * hu, (c_ + J[f"sh_{s_}"]) / 2 - dn * 0.02 * hu, J[f"sh_{s_}"] + (c_ - J[f"sh_{s_}"]) * 0.15], 0.3, 0.9, 0.1)
            _cue(F, "chest", "collarbones", "front")
    if FG.is_back(Y["chest"]):
        if "spine" in want: stroke("spine", [J["neck"] + dn * 0.2 * hu, (J["neck"] + J["waist"]) / 2, J["waist"] + dn * 0.2 * hu], 0.1, 0.8, 0.1); _cue(F, "chest", "spine", "back")
        if "shoulder_blades" in want:
            for s_ in ("n", "f"):
                b_ = J[f"sh_{s_}"] + (J["waist"] - J[f"sh_{s_}"]) * 0.35; stroke(f"blade_{s_}", [b_ - dn * 0.3 * hu, b_ + (J["neck"] - J[f"sh_{s_}"]) * 0.2, b_ + dn * 0.3 * hu], 0.1, 0.9, 0.1)
            _cue(F, "chest", "shoulder_blades", "back")
    if FG.is_front(Y["pelvis"]) and "centre_seam" in (op.get("parts") or ()):   # the crotch fold / centre seam from the belly into the Y of the groin
        cr_ = np.asarray(FG.groin_points({k: tuple(v) for k, v in J.items()}, meta, bd)[1]); top_ = J["pelvis"] + (J["waist"] - J["pelvis"]) * 0.12 + ax * py * bd["waist"] * hu * 0.5
        stroke("centre_seam", [top_, (top_ + cr_) / 2 + ax * py * 0.04 * hu, cr_], 0.2, 1.0, 0.5); _cue(F, "pelvis", "centre_seam", "front")
    if FG.is_front(Y["pelvis"]) and "hip_bones" in want:
        for s_ in ("n", "f"):
            h_ = J[f"hip_{s_}"] - dn * 0.3 * hu; stroke(f"hipbone_{s_}", [h_, h_ + dn * 0.1 * hu + (J["pelvis"] - J[f"hip_{s_}"]) * 0.3], 0.3, 0.8, 0.1)
        _cue(F, "pelvis", "hip_bones", "front")
    if FG.is_back(Y["pelvis"]) and "glutes" in want:
        for s_ in ("n", "f"):
            h_ = J[f"hip_{s_}"]; stroke(f"glute_{s_}", [J["pelvis"] + dn * 0.2 * hu, h_ + dn * 0.55 * hu, h_ + dn * 0.3 * hu + (h_ - J["pelvis"]) * 0.8], 0.2, 1.0, 0.1)
        _cue(F, "pelvis", "glute", "back")
    if "kneecaps" in want:
        for s_ in ("n", "f"):
            if FG.is_front(Y[f"shin_{s_}"]):
                k_ = J[f"kn_{s_}"]; t_ = (J[f"an_{s_}"] - k_) / (np.hypot(*(J[f"an_{s_}"] - k_)) or 1); n_ = np.array([-t_[1], t_[0]]); r_ = 0.14 * hu * bd["limb"]
                stroke(f"knee_{s_}", [k_ - n_ * r_ + t_ * r_ * 0.3, k_ + t_ * r_ * 1.2, k_ + n_ * r_ + t_ * r_ * 0.3], 0.1, 0.8, 0.1); _cue(F, f"shin_{s_}", "kneecap", "front")
    st.op_info.update({"drawn": made, "yaw": {k: round(v, 1) for k, v in Y.items()}})


def h_plan(st, op, oid):
    """mass-first plan (Speed): the scheme in three values before any line; later `mass` ops use these values"""
    st.plan = {"values": op.get("values", {"light": 0.78, "half": 0.52, "dark": 0.24}), "focal": op.get("focal"), "notes": op.get("notes", "")}
    st.op_info["plan"] = st.plan


def h_mass(st, op, oid):
    """flat value polygons (light / half / dark) on a draft `masses` layer: the picture as three tones before detail"""
    import ops as OPS
    vals = getattr(st, "plan", {}).get("values", {"light": 0.78, "half": 0.52, "dark": 0.24})
    tone = op.get("tone", "half"); v = float(vals.get(tone, tone) if not isinstance(tone, (int, float)) else tone)
    if op.get("from") == "silhouette":
        g = unary_union([it["geom"] for L in st.layers if L.kind in ("fill",) for it in L.items if it.get("pieces")] or
                        [it["geom"] for L in st.layers for it in L.items if it.get("geom") is not None])
    else: g = Polygon([GS.pt(p, st) for p in op["poly"]]).buffer(0)
    L = st.layer(op.get("layer", "masses"), required=False)
    if L is None: L = OPS.ensure_layer(st, op.get("layer", "masses"), "vector", draft=op.get("draft", True)); L.draft = op.get("draft", True); L.export = not L.draft
    L.palette_locked = False
    # the value is stored as a grey in L* terms (a tone, not a colour)
    rgb = pen.to_hex([v, v, v]); grey = rgb
    iid = op.get("id") or st.new_item_id(f"mass_{tone}")
    _put(st, L, {"id": iid, "kind": "mass", "spec": op, "pieces": [(g, grey, 1.0)], "centre": None, "geom": None})
    st.op_info.update({"item": iid, "tone": tone, "value": v})


def h_thumb(st, op, oid):
    """a tiny thumbnail of the current picture kept as a reference layer (compare the finish against the first scheme)"""
    pm = R.composite(st, st.frame); im = R.to_image(pm, "#ffffff"); s = int(op.get("size", 48))
    from PIL import Image
    small = im.resize((max(2, round(im.width * s / max(im.size))), max(2, round(im.height * s / max(im.size)))), Image.BOX).resize(im.size, Image.NEAREST)
    import ops as OPS
    L = OPS.ensure_layer(st, op.get("layer", "thumb"), "reference"); L.visible = op.get("visible", False)
    L.px = R.to_premult(np.asarray(small.convert("RGBA"), np.float32) / 255.0); L.touch(); st.op_info["thumb"] = s


EDGE_MODES = {"lost": (0.12, 0.5), "soft": (0.5, 0.75), "firm": (1.0, 1.0), "hard": (1.0, 1.3)}   # (opacity, width)


def h_edges(st, op, oid):
    """lost / soft / firm / hard spans on LINE items only (the fill and silhouette are untouched, so silhouette checks
    never break). auto: soft on the shadow side, firm on the light side, hard near the focal point."""
    import brushes, ops as OPS
    L, it = st.find_item(op["target"])
    if it["kind"] != "stroke" or not it.get("centre"): raise BadOp("edges works on line items (strokes / ink_forms)", "pick an ink item; fills are never edited")
    cls = OPS.item_centrelines(it); out = []
    for k, c in enumerate(cls):
        P_ = np.asarray(c["points"], float); n = len(P_); u, _ = brushes._arc(c["points"])
        opa = np.asarray(c.get("opacity") or [1.0] * n, float); W = np.asarray(c["widths"], float)
        if op.get("auto"):
            facing = np.asarray((it.get("facing") or [[0] * n])[k] if it.get("facing") and k < len(it["facing"]) else [0] * n, float)
            if len(facing) != n: facing = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(facing)), facing)
            # line art loses its edge in the LIGHT (the shadow side keeps its weight, so LINE_LIGHT_SIDE still holds);
            # ends keep full width so joins never open (NEAR_MISS)
            lit = facing > 0.35; mo = np.where(lit, 0.85, 1.0); mw = np.where(lit, 0.8, 1.0)
            if op.get("focal") is not None:
                d = np.hypot(*(P_ - np.asarray(op["focal"], float)).T); r = float(op.get("focal_r", 25))
                far = np.clip((d - r) / (2 * r), 0, 1)              # firm -> soft with distance from the focal point
                mo = mo * (1 - 0.15 * far); near = d < r; mo[near] = 1.0; mw[near] = 1.2
            sil = np.asarray((it.get("sil") or [[0] * n])[k] if it.get("sil") and k < len(it["sil"]) else [0] * n, float)
            if len(sil) != n: sil = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(sil)), sil)
            keep = (sil > 0.5) | (np.minimum(u, 1 - u) < 0.06)   # the silhouette and line ends are never softened
            mo[keep] = np.maximum(mo[keep], 1.0); mw[keep] = np.maximum(mw[keep], 1.0)
            opa, W = opa * mo, W * mw
        for sp in op.get("spans", []):
            if sp.get("item", k) != k: continue
            a, b = sp["at"]; o_, w_ = EDGE_MODES[sp["mode"]]; win = brushes._span_window(u, [a, b], 0.04)
            opa = opa * (1 - win) + opa * o_ * win; W = W * (1 - win) + W * w_ * win
        out.append(dict(c, widths=W.tolist(), opacity=opa.tolist()))
    OPS.put_centrelines(st, L, it, out); st.op_info["item"] = it["id"]


HANDLERS_FIG = {"smooth_forms": h_smooth_forms, "anatomy": h_anatomy, "construct_head": h_construct_head, "construct_body": h_construct_body, "construct_hand": h_construct_hand,
                "construct_foot": h_construct_foot, "construct_garment": h_construct_garment, "construct_prop": h_construct_prop,
                "construct_effect": h_construct_effect, "construct_horror": h_construct_horror, "construct_scene": h_construct_scene, "plan": h_plan, "mass": h_mass, "thumb": h_thumb, "edges": h_edges, "style": h_style, "weapon": h_weapon, "armor_plate": h_armor_plate, "vignette": h_vignette, "figure": h_figure, "limb": h_limb, "torso": h_torso, "fist": h_fist, "foot": h_foot, "face": h_face, "hair": h_hair,
                "folds": h_folds, "forms_to_flats": h_forms_to_flats, "ink_forms": h_ink_forms, "spot_blacks": h_spot_blacks,
                "ghost": h_ghost, "anomaly": h_anomaly, "fog": h_fog, "speedlines": h_speedlines, "focuslines": h_focuslines, "burst": h_burst}
