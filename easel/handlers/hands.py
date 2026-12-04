"""hands, feet and held props (Phase 10). Every visible mark is a `path` fill or a `path` stroke from hands.py forms, painted back to front by 3D depth.

 hand       a hand standalone, on a rigged figure, or closed around a shaft
 held_prop  a straight prop drawn through its grip centres; reads the grip anchors, so `update` of the figure moves it
 foot3d     barefoot or in a fitted shoe, standing on a ground line

Dependencies are observed: a figure hand reads the doll (the rig); a held prop reads `hand.ID.*` anchors, so a pose change re-solves the hand and moves the staff.
"""
import math
import numpy as np
from shapely.affinity import translate
from shapely.geometry import LineString, MultiLineString, MultiPoint, Point, Polygon
from shapely.ops import unary_union, linemerge
from core import BadOp

OP_DOC = r"""
HANDS AND FEET (Phase 10; hands.py: forms solved in 3D, drawn back to front; numbers cited in hands.py)
 hand       standalone {"id": "h1", "layer": "hands", "side": "l|r", "at": [x, y] wrist, "L": 120, "view": "back|palm|thumb|pinky", "roll": deg, "yaw": deg, "pitch": deg, "lens": 0}
            on a figure {"id": "h1", "figure": "kai", "side": "l|r", "trim_arm": true}   the wrist and frame come from the rig; `update` of the figure carries the hand
            pose: "pose": "relaxed|open|flat|point|fist|claw|pinch|clasped", "curl": {"i": [mcp, pip, dip], ...}, "spread": [i, m, r, l], "thumb": [abduct, mcp, ip]
            grip: "pose": "grip", "grip": {"at": [x, y], "dir": deg on canvas | "dir3": [x, y, z], "radius": .095 (hand lengths), "back": [x, y, z] (where the back of the hand faces),
                  "thumb_sign": 1|-1 (which end of the shaft the thumb points to), "thumb": "wrap|along", "oblique": 12, "lands": .6, "other": "r" (the other hand on the same shaft: axis runs between the wrists), "shaft": true draws a segment of the shaft between the two layers, "shaft_len": L units}
            ink: "fill": "skin", "shade": "skin.shadow", "line": "ink", "weight": 1, "nail": colour. Writes anchors hand.ID.wr / .c / .ax (and .r0) and st.hand_reports[ID].
 held_prop  {"id": "staff", "layer": "prop", "hands": ["h1", "h2"], "extend": [2.0, 2.0] (hand lengths past the grip centres), "fill": "wood", "shade": "wood.shadow", "line": "ink"}   a shaft through the grip centres, between the hands' back and front layers
 foot3d     {"id": "f1", "layer": "feet", "side": "l|r", "at": [x, y] ankle, "F": 150, "view": "outer|inner|front|top", "roll", "pitch", "yaw", "shoe": null|{"type": "shoe|boot|sandal", "height": .9, "heel": .1}, "ground": y}
            or {"figure": "kai", "side": "l|r"}   the ankle and foot frame come from the rig; a declared ground line is matched (contact shadow and contact check)
"""


def _ops(): import ops as OPS; return OPS


def _F(st, name):
    F = getattr(st, "figures", {}).get(name)
    if F is None or F.get("meta", {}).get("rig") is None: raise BadOp(f"no rigged figure '{name}'", 'draw it first with {"op": "figure", "name": ..., "rig": {...}}')
    st.dolls[name]   # recorded read: the hand depends on the pose
    return F


def _fit(coords, closed, tol):
    import curves as CV
    path = CV.fit_points([list(c) for c in coords], closed=closed, tol=tol)
    return _clamp_handles(path)


def _clamp_handles(path):
    """the curve fit can throw a long handle on a short, noisy run, which shows as a spike of ink: keep each handle within half the distance to its neighbour node"""
    for sp in path["subpaths"]:
        nodes = sp["nodes"]; n = len(nodes)
        for i, nd in enumerate(nodes):
            p = np.asarray(nd["p"], float)
            for key, j in (("in", i - 1), ("out", i + 1)):
                h = nd.get(key)
                if h is None: continue
                if not sp.get("closed") and (j < 0 or j >= n): continue
                q = np.asarray(nodes[j % n]["p"], float); d = float(np.linalg.norm(q - p)); hl = float(np.hypot(h[0], h[1]))
                if hl > d * .5 and hl > 1e-9:
                    nd[key] = [h[0] * d * .5 / hl, h[1] * d * .5 / hl]
    return path


def _renumber(subs):
    k = 0
    out = []
    for sp in subs:
        nodes = []
        for n in sp["nodes"]:
            k += 1; nodes.append(dict(n, id=f"n{k}"))
        out.append(dict(sp, nodes=nodes))
    return out


def _poly_path(g, tol):
    import curves as CV
    polys = [g] if g.geom_type == "Polygon" else [q for q in getattr(g, "geoms", []) if q.geom_type == "Polygon"]
    subs = []
    for p in sorted(polys, key=lambda q: -q.area):
        if p.area < 1e-3: continue
        path = _fit(list(p.exterior.coords)[:-1], True, tol); subs += path["subpaths"]
    return {"type": "path", "fill_rule": "evenodd", "subpaths": _renumber(subs)} if subs else None


def _runs(geom):
    if geom is None or geom.is_empty: return []
    if geom.geom_type == "LineString": return [geom]
    if geom.geom_type == "MultiLineString":
        m = linemerge(geom); return [m] if m.geom_type == "LineString" else list(m.geoms)
    if hasattr(geom, "geoms"): return [g for q in geom.geoms for g in _runs(q)]
    return []


def _draw_fill(st, L, iid, poly, fill, tol):
    OPS = _ops()
    path = _poly_path(poly, tol)
    if path is None: return
    OPS.put_item(st, L, OPS.gen_shape(st, {"shape": path, "fill": fill, "line": None}, L, iid))


def _draw_lines(st, L, iid, runs, width, color, tol, min_len=None):
    OPS = _ops()
    runs = [r for r in runs if r.length > (min_len if min_len is not None else width * 1.5)]
    if not runs: return
    import curves as CV
    subs = []
    for r in runs:
        c = list(r.coords)
        p = _fit(c, False, tol); subs += p["subpaths"]
    if not subs: return
    path = {"type": "path", "fill_rule": "evenodd", "subpaths": _renumber(subs)}
    prof = [[0, width * .45], [.12, width], [.88, width], [1, width * .45]]
    spec = {"gesture": {"g": "path", "path": path, "width": prof}, "color": color, "taper": [0, 0]}
    OPS.put_item(st, L, OPS.gen_stroke(st, spec, L, iid))


def _shadow(poly, light, amt):
    lx, ly = light
    s = poly.difference(translate(poly, lx * amt, ly * amt))
    r = amt * .15
    s = s.buffer(r).buffer(-r * 2).buffer(r)
    return s.intersection(poly.buffer(-.05)).buffer(0)


def _boundary(poly):
    if poly.geom_type == "Polygon": return LineString(poly.exterior.coords)
    return MultiLineString([LineString(p.exterior.coords) for p in poly.geoms if p.geom_type == "Polygon"])


def _layers(st, op):
    OPS = _ops()
    front = op.get("layer", st.active or "hands"); back = op.get("back_layer") or f"{front}_back"
    Lf = OPS.ensure_layer(st, front, "vector"); Lb = OPS.ensure_layer(st, back, "vector", below=front)
    return Lf, Lb


def h_hand(st, op, oid):
    import hands as H
    iid = op.get("id")
    if not iid: raise BadOp('hand needs "id"', 'e.g. {"op": "hand", "id": "h1", "side": "r", "at": [100, 200], "L": 120}')
    side = op.get("side", "r")
    if side not in ("l", "r"): raise BadOp(f"bad side '{side}'", "l or r")
    pose = op.get("pose", "relaxed"); fig = op.get("figure"); hu = 1.0
    grip = op.get("grip") if pose == "grip" else None
    if pose == "grip" and not grip: raise BadOp('pose "grip" needs "grip": {...}', "see the hand op doc")
    if fig:
        Fg = _F(st, fig); rig = Fg["meta"]["rig"]; hu = Fg["meta"]["hu"]; s = 1.0 if side == "l" else -1.0
        _drop_auto(st, Fg, f"hand_{side}", iid)
        Rh = np.asarray(rig["frames"][f"hand_{side}"], float); F0 = Rh @ np.array([0, -1.0, 0]); I0 = Rh @ np.array([s, 0, 0.0]); B0 = Rh @ np.array([0, 0, -1.0])
        W = np.asarray(rig["joints3d"][f"wr_{side}"], float); L = float(rig["lengths"]["hand"]) * float(op.get("scale", 1.0)); cam = H.RigCam(rig, hu); sr = hu
    else:
        if "at" not in op or "L" not in op: raise BadOp('a standalone hand needs "at" and "L"', 'add "figure" to attach it to a rig')
        at = op["at"]; L = float(op["L"]); cam = H.Cam(at, 1.0, float(op.get("lens", 0.0))); W = np.zeros(3); sr = 1.0
        F0, I0, B0 = H.frame_standalone(side, op.get("view", "back"), float(op.get("roll", 0.0)), float(op.get("yaw", 0.0)), float(op.get("pitch", 0.0)))
    F, I, B = F0, I0, B0; shaft = None; rep = None; chains = None
    if pose == "grip":
        R = float(grip.get("radius", .095))
        # shaft direction: between the two wrists, or a world / canvas direction
        if grip.get("other") and fig:
            other = rig["joints3d"][f"wr_{grip['other']}"]; d3 = np.asarray(other, float) - W
        elif "dir3" in grip: d3 = np.asarray(grip["dir3"], float)
        elif "dir" in grip:
            a = math.radians(float(grip["dir"])); d3 = np.array([math.cos(a), -math.sin(a), 0.0])
        else: d3 = I0
        if np.linalg.norm(d3) < 1e-6: raise BadOp("grip direction is zero", "the two wrists coincide; give dir3")
        ts = grip.get("thumb_sign")
        if ts is None: ts = 1.0 if float(np.dot(H._u(d3), I0)) >= 0 else -1.0
        if fig and st.engine_level >= 2 and "back" not in grip:     # level 2: unless told otherwise the back of the hand is set so the wrist runs into the forearm, not out the far side of the shaft
            armdir = H._u(W - np.asarray(rig["joints3d"][f"el_{side}"], float)); u_s = H._u(d3) * float(ts)
            Fw = armdir - u_s * float(np.dot(armdir, u_s))
            if np.linalg.norm(Fw) > 1e-4:
                Fw = H._u(Fw); back = np.cross(Fw, u_s) if side == "r" else np.cross(u_s, Fw)
            else: back = B0
        else: back = np.asarray(grip.get("back", B0.tolist()), float)
        F, I, B = H.frame_for_grip(side, d3, back, thumb_sign=float(ts), oblique=grip.get("oblique"))
        chains, rep = H.solve_grip(R, oblique=grip.get("oblique"), thumb=grip.get("thumb", "wrap"), thumb_lands=grip.get("lands"))
        rep["side"] = side
        if not fig and "at" in grip:   # the shaft passes through the given canvas point: slide the wrist so it does
            tgt = np.array([grip["at"][0] - at[0], -(grip["at"][1] - at[1]), 0.0]); Cw = H._world(W, F, I, B, L)(np.asarray(rep["shaft"]["C"]))
            W = W + (tgt - np.array([Cw[0], Cw[1], 0.0]))
        C3 = H._world(W, F, I, B, L)(np.asarray(rep["shaft"]["C"])); u3 = H._u(I * rep["shaft"]["u"][0] + F * rep["shaft"]["u"][1] + B * rep["shaft"]["u"][2])
        shaft = {"C": C3, "u": u3, "R": R * L}
    if chains is None:
        try: chains = H.hand_rest(pose, op.get("curl"), op.get("spread"), op.get("thumb"))
        except ValueError as e: raise BadOp(str(e), "see the hand op doc")
    plan = H.plan_hand(chains, W, F, I, B, L, cam, side, shaft=shaft, sr=sr, ppu=st.ppu)
    Lf, Lb = _layers(st, op)
    _paint(st, op, iid, plan, Lf, Lb, L, cam, shaft, sr, W, F)
    # anchors for the prop binding and dependents (points in canvas; a radius in the x of .r0)
    wp = H._world(W, F, I, B, L); wxy, _ = cam(wp((0, 0, 0))); anchors = {f"hand.{iid}.wr": wxy}
    if shaft is not None:
        (c2, _), (a2, _) = cam(shaft["C"]), cam(shaft["C"] + shaft["u"] * L)
        anchors[f"hand.{iid}.c"] = c2; anchors[f"hand.{iid}.ax"] = a2
        anchors[f"hand.{iid}.r0"] = (shaft["R"] * sr, 0.0)
    for k, v in anchors.items(): st.anchors[k] = (float(v[0]), float(v[1]))
    for nm, p in hand21(chains, wp, cam, wxy).items(): st.anchors[f"hand21.{side.upper()}.{nm}"] = (float(p[0]), float(p[1]))     # refs reads these (cmp_hand); the last hand drawn on a side wins
    if op.get("entity", True) and "entity" in _ops().HANDLERS and fig:
        try: _ops().apply(st, {"op": "entity", "id": f"hand.{iid}", "kind": "hand", "name": iid, "parent": fig}, oid)
        except BadOp: pass
    front_union = unary_union([f["poly"] for f in plan["forms"] if f["group"] == "front"]) if plan["forms"] else None
    meta = {"id": iid, "px_per_L": sr, "front_union": front_union, "back_layer": Lb.name, "front_layer": Lf.name, "side": side, "pose": pose, "figure": fig, "L": L, "L_px": plan["L_px"], "lod": plan["lod"], "forms": [{"name": f["name"], "kind": f["kind"], "z": round(f["z"], 3), "group": f["group"]} for f in plan["forms"]],
            "wrist": [float(wxy[0]), float(wxy[1])], "joints": {k: [w.tolist() for w in v["pts"]] for k, v in chains.items()}, "frame": {"F": F.tolist(), "I": I.tolist(), "B": B.tolist(), "W": W.tolist()},
            "grip": rep, "metrics": H.grip_metrics(chains, rep, F, I, B, W, L) if rep else None, "ground": None}
    if fig: meta["forearm_end"] = _forearm_end(st, fig, side, cam, sr)
    if not hasattr(st, "hand_reports"): st.hand_reports = {}
    st.hand_reports[iid] = meta
    st.op_info.update({"item": f"{iid}_palm", "hand": iid, "forms": len(plan["forms"])})
    if fig and op.get("trim_arm", True) and not Fg.get("no_ext"): _trim_arm(st, Fg, side, W, F0, I0, B0, L, cam, hu)


def hand21(chains, wp, cam, wxy):
    """the 21 landmarks in the order the references mark them: wrist, thumb cmc/mcp/ip/tip, each finger mcp/pip/dip/tip"""
    out = {"wrist": wxy}
    for j, nm in enumerate(("cmc", "mcp", "ip", "tip")): out[f"thumb_{nm}"] = cam(wp(chains["thumb"]["pts"][j]))[0]
    for fn in ("index", "middle", "ring", "pinky"):
        for j, nm in enumerate(("mcp", "pip", "dip", "tip")): out[f"{fn}_{nm}"] = cam(wp(chains[fn]["pts"][j]))[0]
    return out


def _drop_auto(st, Fg, key, iid):
    """a `hand`/`foot3d` drawn for a figure replaces the one its body op made by default: the figure has one hand per side"""
    auto = (Fg.get("auto_parts") or {}).get(key)
    if not auto or auto == iid: return
    Fg["auto_parts"].pop(key, None)
    for L in st.layers:
        keep = [it for it in L.items if not (it.get("id") == auto or str(it.get("id", "")).startswith(auto + "_"))]
        if len(keep) != len(L.items): L.items = keep; L.touch()
    getattr(st, "hand_reports", {}).pop(auto, None); getattr(st, "foot_reports", {}).pop(auto, None)


def _forearm_end(st, fig, side, cam, sr):
    rig = st.figures[fig]["meta"]["rig"]; return cam(np.asarray(rig["joints3d"][f"wr_{side}"], float))[0]


def _item_like(it, pieces, geom):
    d = dict(it); d["pieces"] = pieces; d["geom"] = geom; return d


def _trim_arm(st, Fg, side, W, F, I, B, L, cam, hu):
    """the rig's mitten is construction: take it out of the arm so the drawn hand is the only hand. Cuts the arm fill, shade and line items by the hand's 3D box (with a margin at the wrist so the forearm still reaches it)."""
    import hands as H
    OPS = _ops(); base = Fg.get("body_id")
    if not base: return
    corners = []
    for rr in (-.5, .5):
        for ff in (.05, 1.15):
            for dd in (-.35, .35): corners.append(cam(W + I * rr * L + F * ff * L + B * dd * L)[0])
    cut = MultiPoint(corners).convex_hull
    for lid in [f"{base}_arm_{side}", f"{base}_arm_{side}_shade"]:
        Ly, i, it = None, None, None
        for La in st.layers:
            for j, x in enumerate(La.items):
                if x.get("id") == lid: Ly, i, it = La, j, x
        if it is None: continue
        pieces = [(g.difference(cut), c, o) for g, c, o in it.get("pieces", [])]
        geom = it.get("geom")
        OPS.put_item(st, Ly, _item_like(it, pieces, geom.difference(cut) if geom is not None else None))
    # the outline item of the body: cut its strokes the same way
    for La in st.layers:
        for x in list(La.items):
            if x.get("id", "").startswith(f"{base}_") and x.get("kind") == "stroke" and any(s in x["id"] for s in ("outline", "interior", "lines")):
                pieces = [(g.difference(cut), c, o) for g, c, o in x.get("pieces", [])]
                OPS.put_item(st, La, _item_like(x, pieces, x.get("geom")))


def _paint(st, op, iid, plan, Lf, Lb, L, cam, shaft, sr, W, F):
    import hands as H
    fill = op.get("fill", "skin"); shade = op.get("shade", "skin.shadow"); ink = op.get("line", "ink"); weight = float(op.get("weight", 1.0))
    nail_c = op.get("nail", fill); Lpx = L * sr
    wid = max(.32, min(2.4, Lpx * .0085)) * weight
    tol = Lpx * .004
    light = st.light; forms = plan["forms"]; drawn_shaft = False
    wrist_px = cam(H._world(W, F, np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), L)((0, 0, 0)))[0] if False else None
    def _order_key(f): return 0 if f["group"] == "back" else 1
    want_shaft = op.get("grip", {}).get("shaft") if op.get("pose") == "grip" else False
    forms2 = sorted(forms, key=lambda f: 0 if f["group"] == "back" else 1)
    for f in forms2:
        layer = Lb if f["group"] == "back" else Lf
        if want_shaft and not drawn_shaft and f["group"] != "back":
            _draw_shaft(st, iid, Lf, shaft, op, cam, L, sr, wid, tol, ink, shade); drawn_shaft = True
        nm = f["name"]; poly = f["poly"]
        if poly.is_empty: continue
        _draw_fill(st, layer, f"{iid}_{nm}", poly, fill, tol)
        if shade:
            amt = (L * sr) * (.06 if f["kind"] in ("finger", "thumb") else .11)
            s = _shadow(poly, light, amt)
            if f["kind"] == "palm":   # no form shadow where the palm runs into the forearm
                wc = cam(H._world(W, F, np.array([1, 0, 0.]), np.array([0, 0, 1.]), L)((0, 0, 0)))[0]; s = s.difference(Point(wc).buffer(Lpx * .3))
            if not s.is_empty and s.area > (L * sr * .012) ** 2: _draw_fill(st, layer, f"{iid}_{nm}_shade", s, shade, tol)
        bnd = _boundary(poly)
        tr = f.get("trim")
        if tr is not None: bnd = bnd.difference(tr.buffer(-max(.1, Lpx * .004)))
        if f["kind"] == "palm":
            wc = cam(H._world(W, F, np.array([1, 0, 0.]), np.array([0, 0, 1.]), L)((0, 0, 0)))[0]
            bnd = bnd.difference(Point(wc).buffer(Lpx * .24))
        w = wid * (.82 if f["kind"] == "palm" else .72)
        _draw_lines(st, layer, f"{iid}_{nm}_line", _runs(bnd), w, ink, tol)
        # this form's marks sit directly above it, so anything drawn later covers them (painter's occlusion)
        for m in _owned(f, plan["marks"]): _draw_mark(st, layer, iid, m, nail_c, ink, tol, wid, owner_poly=poly)
    if want_shaft and not drawn_shaft: _draw_shaft(st, iid, Lf, shaft, op, cam, L, sr, wid, tol, ink, shade)
    st.op_info["lod"] = plan["lod"]


def _owned(form, marks):
    out = []
    for m in marks:
        if m.get("owner") == "palm": match = form["kind"] == "palm"
        else:
            nm = form["name"].split("_")[0]; match = m["of"] == nm and (m.get("seg") is None or m.get("seg") in (form.get("seg") or []))
        if match and not m.get("_used"):
            m["_used"] = True; out.append(m)
    return out


def _draw_mark(st, L, iid, m, nail_c, ink, tol, wid, owner_poly=None):
    W = wid * .62; mid = f"{iid}_mk_{m['type']}_{m.get('name', '')}_{len(L.items)}"
    if m["type"] == "nail":
        _draw_fill(st, L, mid, m["poly"], nail_c, tol); _draw_lines(st, L, mid + "_ln", _runs(_boundary(m["poly"])), W * .75, ink, tol)
    else:
        line = LineString(m["pts"])
        if owner_poly is not None: line = line.intersection(owner_poly.buffer(-wid * .2))   # a mark stays on its own form
        _draw_lines(st, L, mid, _runs(line), W * (.72 if m["type"] != "palm_crease" else .8), ink, tol, min_len=wid * 5)   # a foreshortened crease is a speck, not a mark


def _draw_shaft(st, iid, L_, shaft, op, cam, L, sr, wid, tol, ink, shade):
    H_len = float(op["grip"].get("shaft_len", 1.1)) * L
    (a, _), (b, _) = cam(shaft["C"] - shaft["u"] * H_len), cam(shaft["C"] + shaft["u"] * H_len)
    rp = float(shaft["R"]) * sr
    poly = LineString([a, b]).buffer(rp, cap_style=2)
    fill = op["grip"].get("fill", "wood"); fc = fill if _has(st, fill) else None
    _draw_fill(st, L_, f"{iid}_shaft", poly, fc or op.get("fill", "skin"), tol)
    ang = math.atan2(b[1] - a[1], b[0] - a[0]); nx, ny = -math.sin(ang), math.cos(ang)
    lx, ly = st.light; sg = -1 if nx * lx + ny * ly > 0 else 1
    edge = LineString([(a[0] + nx * rp * sg * .55, a[1] + ny * rp * sg * .55), (b[0] + nx * rp * sg * .55, b[1] + ny * rp * sg * .55)]).buffer(rp * .35, cap_style=2).intersection(poly)
    if _has(st, shade): _draw_fill(st, L_, f"{iid}_shaft_sh", edge, f"{fill}.shadow" if _has(st, f"{fill}.shadow") else shade, tol)
    _draw_lines(st, L_, f"{iid}_shaft_ln", _runs(_boundary(poly)), wid * .8, ink, tol)


def _has(st, c):
    if c is None: return False
    if c.startswith("#"): return True
    try: return st.color(c) is not None
    except Exception: return False


def h_held_prop(st, op, oid):
    OPS = _ops()
    iid = op.get("id") or st.new_item_id(f"prop_{oid[:6]}")
    ids = op.get("hands") or []
    if not ids: raise BadOp('held_prop needs "hands": ["h1"] or ["h1","h2"]', "draw hand ops with a grip first")
    pts = []; ax = None; r0 = None; backs = None
    for h in ids:
        c = st.anchors.get(f"hand.{h}.c"); a_ = st.anchors.get(f"hand.{h}.ax"); r_ = st.anchors.get(f"hand.{h}.r0")
        if c is None: raise BadOp(f"no grip anchors for hand '{h}'", "the hand op needs pose grip; order: hands first, then held_prop")
        pts.append(np.asarray(c, float)); ax = np.asarray(a_, float); r0 = float(r_[0])
    fronts = [getattr(st, "hand_reports", {}).get(h, {}).get("front_union") for h in ids]; fronts = [f for f in fronts if f is not None]
    if len(pts) >= 2: a = pts[0]; b = pts[-1]
    else: a = pts[0]; b = ax
    d = b - a; n = float(np.linalg.norm(d))
    if n < 1e-6: raise BadOp("grip centres coincide", "give the hands different grip positions")
    u = d / n
    Lh = float(op.get("L", 0.0)) or float(np.linalg.norm(np.asarray(st.anchors[f"hand.{ids[0]}.wr"], float) - pts[0])) / .367
    ext = op.get("extend", [2.0, 2.0]); e0, e1 = float(ext[0]) * Lh, float(ext[1]) * Lh
    if len(pts) < 2: b = a  # one hand: extend both ways from the grip centre
    a2, b2 = a - u * e0, b + u * e1
    prev = getattr(st, "hand_reports", {}).get(ids[0], {})
    layer = op.get("layer") or "prop"; back = op.get("hand_back_layer") or (op.get("hand_layer") or "hands") + "_back"
    if st.layer(layer, required=False) is None:
        OPS.ensure_layer(st, layer, "vector", above=back) if st.layer(back, required=False) is not None else OPS.ensure_layer(st, layer, "vector")
    L = OPS.vlayer(st, layer)
    poly = LineString([tuple(a2), tuple(b2)]).buffer(r0, cap_style=2)
    fill = op.get("fill", "wood"); tol = max(.2, r0 * .05)
    _draw_fill(st, L, iid, poly, fill, tol)
    wd = max(.4, min(2.2, r0 * .12)) * float(op.get("weight", 1.0))
    if op.get("shade") is not False:
        sh = op.get("shade") or (f"{fill}.shadow" if _has(st, f"{fill}.shadow") else None)
        if sh:
            nx, ny = -u[1], u[0]; lx, ly = st.light; sg = -1 if nx * lx + ny * ly > 0 else 1
            band = LineString([tuple(a2 + np.array([nx, ny]) * r0 * sg * .5), tuple(b2 + np.array([nx, ny]) * r0 * sg * .5)]).buffer(r0 * .5, cap_style=2).intersection(poly)
            if not band.is_empty: _draw_fill(st, L, f"{iid}_sh", band, sh, tol)
    if fronts and op.get("contact_shadow", True):   # contact: a soft dark band on the shaft where the fingers press (DATA/hands: pads compress on contact, hands2 p41); estimated width
        ring = unary_union(fronts).buffer(r0 * .13).difference(unary_union(fronts)).intersection(poly)
        sh_c = op.get("contact_color") or (f"{fill}.shadow" if _has(st, f"{fill}.shadow") else op.get("line", "ink"))
        if not ring.is_empty and ring.area > r0 * r0 * .02: _draw_fill(st, L, f"{iid}_contact", ring.buffer(0), sh_c, tol)
    _draw_lines(st, L, f"{iid}_ln", _runs(_boundary(poly)), wd, op.get("line", "ink"), tol)
    if not hasattr(st, "hand_reports"): st.hand_reports = {}
    r0_h = getattr(st, "hand_reports", {}).get(ids[0], {})
    st.hand_reports.setdefault("_held", {})[iid] = {"hands": ids, "axis": [a2.tolist(), b2.tolist()], "r0": r0, "layer": L.name, "back_layer": r0_h.get("back_layer"), "front_layer": r0_h.get("front_layer")}
    st.op_info.update({"item": iid, "held_by": ids})


def _foot_frame(st, op):
    import hands as H, figure as FG
    side = op.get("side", "r")
    if side not in ("l", "r"): raise BadOp(f"bad side '{side}'", "l or r")
    fig = op.get("figure")
    if fig:
        Fg = _F(st, fig); rig = Fg["meta"]["rig"]; hu = Fg["meta"]["hu"]; s = 1.0 if side == "l" else -1.0
        Rf = np.asarray(rig["frames"][f"foot_{side}"], float); A = Rf @ np.array([0, 0, 1.0]); U = Rf @ np.array([0, 1.0, 0]); Lat = Rf @ np.array([-s, 0, 0.0])   # medial points to the figure's centre
        ank = np.asarray(rig["joints3d"][f"an_{side}"], float); Flen = float(rig["lengths"]["foot"]) * float(op.get("scale", 1.0)); cam = H.RigCam(rig, hu)
        return A, Lat, U, ank, Flen, cam, hu, side
    if "at" not in op or "F" not in op: raise BadOp('a standalone foot needs "at" and "F"', 'or add "figure"')
    view = op.get("view", "outer"); Flen = float(op["F"]); s = 1.0 if side == "l" else -1.0
    # base: viewed from the outer side, toe to the right: A = +x, U = +y; the near side is lateral for that foot
    A0 = np.array([1.0, 0, 0]); U0 = np.array([0, 1.0, 0]); Lat0 = np.array([0, 0, -1.0])       # the far side (medial) is away: viewer on the outer side
    M = {"outer": np.eye(3), "inner": H._Rax([0, 1.0, 0], 180), "front": H._Rax([0, 1.0, 0], -90), "top": H._Rax([1.0, 0, 0], 70), "three_quarter": H._Rax([0, 1.0, 0], 42)}
    if view not in M: raise BadOp(f"unknown foot view '{view}'", "outer|inner|front|top|three_quarter")
    roll = float(op.get("roll", 0.0)); yaw = float(op.get("yaw", 0.0)); pitch = float(op.get("pitch", 0.0))
    R = H._Rax([0, 0, 1.0], roll) @ H._Rax([1.0, 0, 0], pitch) @ H._Rax([0, 1.0, 0], yaw) @ M[view]
    A = R @ A0; U = R @ U0; Lat = R @ Lat0   # base view: toe to the right, the far side is the big toe side
    return A, Lat, U, np.zeros(3), Flen, H.Cam(op["at"], 1.0, float(op.get("lens", 0.0))), 1.0, side


def _trim_leg(st, op, A, Lat, U, ank, Flen, cam, hu, plan):
    """the rig's construction foot gives way to the drawn foot: cut the leg fill, shade and lines by the foot's hull (forms below the ankle)"""
    OPS = _ops(); Fg = st.figures[op["figure"]]; base = Fg.get("body_id")
    if not base: return
    F = Flen
    def fp(t, lat, up): return ank + A * ((t - .15) * F) + Lat * (lat * F) + U * ((up - .26) * F)
    corners = [cam(fp(t, lat, up))[0] for t in (-.05, 1.05) for lat in (-.22, .22) for up in (-.05, .3)]
    cut = MultiPoint(corners).convex_hull
    side = op.get("side", "r")
    for lid in [f"{base}_leg_{side}", f"{base}_leg_{side}_shade"]:
        Ly, it = None, None
        for La in st.layers:
            for x in La.items:
                if x.get("id") == lid: Ly, it = La, x
        if it is None: continue
        pieces = [(g.difference(cut), c, o) for g, c, o in it.get("pieces", [])]; geom = it.get("geom")
        OPS.put_item(st, Ly, _item_like(it, pieces, geom.difference(cut) if geom is not None else None))
    for La in st.layers:   # the body outline around the construction foot goes too
        for x in list(La.items):
            if x.get("id", "").startswith(f"{base}_") and x.get("kind") == "stroke" and (any(k in x["id"] for k in ("outline", "interior", "lines")) or (st.engine_level >= 2 and x["id"].endswith("_line"))):
                OPS.put_item(st, La, _item_like(x, [(g.difference(cut), c, o) for g, c, o in x.get("pieces", [])], x.get("geom")))


def h_foot(st, op, oid):
    import hands as H
    iid = op.get("id")
    if not iid: raise BadOp('foot3d needs "id"', 'e.g. {"op": "foot", "id": "f1", "side": "r", "at": [100, 200], "F": 150}')
    OPS = _ops(); A, Lat, U, ank, Flen, cam, hu, side = _foot_frame(st, op)
    if op.get("figure"): _drop_auto(st, st.figures[op["figure"]], f"foot_{side}", iid)
    shoe = op.get("shoe"); heel = float(op.get("heel", 0.0)) * Flen
    plan = H.plan_foot(ank, A, Lat, U, Flen, cam, side, shoe=shoe, ppu=st.ppu, heel=float(op.get("heel", 0.0)), sr=hu, leg=op.get("leg_stub", not op.get("figure")))
    L_ = OPS.ensure_layer(st, op.get("layer", st.active or "feet"), "vector")
    fill = op.get("fill", "skin"); shade = op.get("shade", "skin.shadow"); ink = op.get("line", "ink"); weight = float(op.get("weight", 1.0))
    shoe_c = (shoe or {}).get("fill", "leather"); sole_c = (shoe or {}).get("sole", "iron"); straps = [m for m in plan["marks"] if m["type"] == "strap"]
    Fpx = Flen * hu; wid = max(.32, min(2.4, Fpx * .0072)) * weight; tol = Fpx * .004
    ground = op.get("ground")
    if op.get("contact_shadow") and ground is not None:
        gcx = np.mean([f["poly"].centroid.x for f in plan["forms"]]); wid_sh = max(f["poly"].bounds[2] for f in plan["forms"]) - min(f["poly"].bounds[0] for f in plan["forms"])
        ell = Point(gcx, float(ground)).buffer(1.0, 24)
        from shapely.affinity import scale as sc
        ell = sc(ell, wid_sh * .56, Flen * .08 * hu)
        OPS.put_item(st, L_, OPS.gen_shape(st, {"shape": _poly_path(ell, tol), "fill": op["contact_shadow"], "line": None, "opacity": .4}, L_, f"{iid}_contact"))
    forms = sorted(plan["forms"], key=lambda f: f["z"])
    for f in forms:
        c = fill if f["kind"] in ("foot", "toe") else (shoe_c if f["kind"] == "shoe" else sole_c)
        if not _has(st, c): c = "#555555" if f["kind"] == "sole" else fill
        nm = f["name"]; poly = f["poly"]
        _draw_fill(st, L_, f"{iid}_{nm}", poly, c, tol)
        sh = shade if f["kind"] in ("foot", "toe") else (f"{c}.shadow" if _has(st, f"{c}.shadow") else None)
        if sh:
            s = _shadow(poly, st.light, Fpx * (.05 if f["kind"] == "toe" else .09))
            if not s.is_empty and s.area > (Fpx * .012) ** 2: _draw_fill(st, L_, f"{iid}_{nm}_sh", s, sh, tol)
        bnd = _boundary(poly)
        if f.get("trim") is not None: bnd = bnd.difference(f["trim"].buffer(-max(.1, Fpx * .005)))
        _draw_lines(st, L_, f"{iid}_{nm}_ln", _runs(bnd), wid * (.72 if f["kind"] == "toe" else .85), ink, tol)
    for k, m in enumerate(plan["marks"]):
        if m["type"] == "nail":
            _draw_fill(st, L_, f"{iid}_mk{k}", m["poly"], fill, tol); _draw_lines(st, L_, f"{iid}_mk{k}_ln", _runs(_boundary(m["poly"])), wid * .5, ink, tol)
        else:
            w = wid * (1.8 if m["type"] == "strap" else (.8 if m["type"] in ("collar",) else .55))
            _draw_lines(st, L_, f"{iid}_mk{k}", _runs(LineString(m["pts"])), w, shoe_c if m["type"] == "strap" and _has(st, shoe_c) else ink, tol)
    if op.get("figure"):
        if op.get("trim_leg", True) and not st.figures[op["figure"]].get("no_ext"): _trim_leg(st, op, A, Lat, U, ank, Flen, cam, hu, plan)
    st.anchors[f"foot.{iid}.heel"] = tuple(map(float, plan["heel"])); st.anchors[f"foot.{iid}.ball"] = tuple(map(float, plan["ball"]))
    if not hasattr(st, "foot_reports"): st.foot_reports = {}
    bx0 = min(f["poly"].bounds[0] for f in plan["forms"]); bx1 = max(f["poly"].bounds[2] for f in plan["forms"])
    st.foot_reports[iid] = {"id": iid, "side": side, "ground": ground, "ground_y": plan["ground_y"], "ground_x": (bx0 + bx1) / 2, "shoe": shoe, "figure": op.get("figure"), "F": Flen * hu}
    st.op_info.update({"item": iid, "ground_y": round(plan["ground_y"], 2)})


HANDLERS = {"hand": h_hand, "held_prop": h_held_prop, "foot3d": h_foot}
