"""anatomy ops (Phase 7): draw a rigged figure as connected masses, with entities, dependencies and line work from the same 3D solve.

 figure {"rig": {...}}   the 3D skeleton (figure.py RIG_DOC); every other op keeps reading the 2D doll joints it produces
 body                    recipe: figure -> one entity per body part, one body_part op per part in depth order, then body_lines
                         level 2 keys: "extremities": false keeps the construction hand and foot (default: 3D hand and foot3d, replaced by a later hand/foot3d op on that side), "hand_pose", "hand_layer", "foot_layer", "head": false leaves head and neck to a head op
 body_part               one form: flat + form shadow; override `scale|muscle|fat|flex` for a local edit (the joint stays at the joint)
 body_lines              silhouette line + interior lines (occlusion, lost edges at joints, muscle landmarks)
 rig_guide               construction guides: line of action, cross-section rings, joints, landmarks
Nothing here is a raster. Polygons and strokes only; replay needs nothing but the rig and these ops.
"""
import json, math
import numpy as np
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import unary_union, linemerge
from core import BadOp

OP_DOC = r"""
ANATOMY (Phase 7: figure with a "rig" key, then one body op)
 body       {"figure": "kai", "id": "kai", "layer": "body", "fill": "skin", "shade": "skin.shadow", "line": "ink", "parts": {"arm_r": {"scale": 1.2, "muscle": .8, "flex": .6}},
             "shading": true, "marks": true, "entity": true, "weight": 1.0}   the figure as connected masses, parts in depth order, an entity per part
 body_part  {"figure", "part": "arm_r|arm_l|leg_r|leg_l|torso|neck|head", "id": "kai_arm_r", "scale", "muscle", "fat", "flex", ...}   usually made by body; `{"overrides": {"kai_arm_r": {"scale": 1.2}}}` on the body op edits one part (update propagates)
 body_lines {"figure", "id", "line": "ink", "marks": true}   outer silhouette heavy, interior lines thin with occlusion and lost edges; drawn after the fills
 rig_guide  {"figure", "layer": "rig", "show": ["line", "secondary", "joints", "rings"]}   construction overlay from the 3D rig
"""


def _F(st, name):
    F = getattr(st, "figures", {}).get(name)
    if F is None or F.get("meta", {}).get("rig") is None: raise BadOp(f"no rigged figure '{name}'", 'draw it first with {"op": "figure", "name": ..., "rig": {...}}')
    st.dolls[name]   # recorded read: every body op depends on the pose
    return F


def _geom_lines(g):
    if g is None or g.is_empty: return []
    if g.geom_type == "LineString": return [g]
    if g.geom_type == "MultiLineString": return list(g.geoms)
    if hasattr(g, "geoms"): return [q for q in g.geoms if q.geom_type == "LineString"]
    return []


def _parts_for(F, over):
    """cached per figure + per override set: geometry only"""
    import figure as FG
    key = json.dumps(over or {}, sort_keys=True); c = F.setdefault("_rig_cache", {})
    if key not in c: c[key] = FG.rig_parts(F, over)
    return c[key]


def _body_id(op):
    return op.get("id") or op["figure"]


def h_body(st, op, oid):
    import ops as OPS, figure as FG
    name = op["figure"]; F = _F(st, name); base = _body_id(op); over = op.get("parts") or {}
    if st.engine_level >= 2 and op.get("extremities", True): F["no_ext"] = True     # level 2: the mesh stops at wrist and ankle, the 3D hand and foot finish the limb (no construction hand to trim away)
    layer = op.get("layer", "body"); fill, shade, line = op.get("fill", "skin"), op.get("shade", "skin.shadow"), op.get("line", "ink")
    R = _parts_for(F, over); parts = R["parts"]; order = list(R["order"])
    skip = ["head", "neck"] if op.get("head") is False else []     # a `head` op draws its own head and neck: the body's construction ones would show around it
    order = [p for p in order if p not in skip]
    decl = [dict(op="entity", id=name, kind="character", name=name, attrs={"recipe": "body"})]
    tree = {"torso": None, "neck": "torso", "head": "neck", "arm_l": "torso", "arm_r": "torso", "leg_l": "torso", "leg_r": "torso"}
    if op.get("entity", True) and "entity" in OPS.HANDLERS:
        for p in [q for q in parts if q not in skip]:
            decl.append(dict(op="entity", id=f"{name}.{p}", kind="body_part", parent=name if tree[p] is None else f"{name}.{tree[p]}", name=p))
    else: decl = []
    subs = []
    for p in order:
        o = over.get(p) or {}
        subs.append(dict({k: v for k, v in o.items()}, op="body_part", figure=name, part=p, id=f"{base}_{p}", layer=layer, fill=fill, shade=shade if op.get("shading", True) else None,
                         entity=f"{name}.{p}" if decl else None, role="base"))
    subs.append({"op": "body_lines", "figure": name, "id": f"{base}_lines", "layer": op.get("line_layer", layer), "line": line, "marks": op.get("marks", True), "weight": float(op.get("weight", 1.0)), "base": base, "parts": over, "skip": skip,
                 "role": "line", "entity": name if decl else None})
    rels = []
    if decl:
        for p, par in tree.items():
            if par and p in order and (par in order): rels.append(dict(op="relate", a=f"{name}.{p}", rel="attached_to", b=f"{name}.{par}"))
    for sub in decl + subs + rels: OPS.apply(st, sub, oid)
    F["body_id"] = base
    if st.engine_level >= 2 and op.get("extremities", True):      # level 2: the 3D hand and foot replace the rig's mitten and construction foot; a later hand/foot3d op on the same side supersedes these
        hl, fl = op.get("hand_layer", "hands"), op.get("foot_layer", "feet"); auto = F.setdefault("auto_parts", {})
        for s in ("l", "r"):
            hid, fid = f"{base}_hand_{s}", f"{base}_foot_{s}"
            OPS.apply(st, dict(op="hand", id=hid, figure=name, side=s, layer=hl, back_layer=f"{hl}_back", pose=op.get("hand_pose", "relaxed"), fill=fill, shade=shade, line=line, entity=False, weight=float(op.get("weight", 1.0))), oid); auto[f"hand_{s}"] = hid
            OPS.apply(st, dict(op="foot3d", id=fid, figure=name, side=s, layer=fl, fill=fill, shade=shade, line=line, weight=float(op.get("weight", 1.0))), oid); auto[f"foot_{s}"] = fid
    if decl:
        F["parts_entity"] = name
    st.op_info.update({"body": base, "parts": order})


def _smooth(g, hu, amt=.05):
    r = hu * amt
    return g.buffer(r).buffer(-2 * r).buffer(r)


def h_body_part(st, op, oid):
    import ops as OPS, figure as FG, ops_fig as OF
    name, part = op["figure"], op["part"]; F = _F(st, name); hu = F["meta"]["hu"]
    over = {part: {k: op[k] for k in ("scale", "muscle", "fat", "flex") if op.get(k) is not None}} if any(op.get(k) is not None for k in ("scale", "muscle", "fat", "flex")) else {}
    if part not in ("torso", "neck", "head", "arm_l", "arm_r", "leg_l", "leg_r"): raise BadOp(f"unknown part '{part}'", "torso|neck|head|arm_l|arm_r|leg_l|leg_r")
    # geometry from the shared model, with this part's overrides on top of the body's; the override only reaches this part's own meshes
    all_over = dict(F.get("_body_over") or {})
    if over: all_over.update(over)
    P = FG.rig_parts(F, all_over)["parts"][part] if over else _parts_for(F, all_over)["parts"][part]
    built = F.setdefault("rig_built", {}); built[part] = P
    L = OPS.ensure_layer(st, op.get("layer", "body"), "vector")
    poly = _smooth(P["poly"], hu, .012)
    iid = op["id"]
    OPS.put_item(st, L, OF._shape_item(st, iid, poly, op.get("fill", "skin"), {k: v for k, v in op.items() if k not in ("op", "layer", "id")}))
    if op.get("shade"):
        g = FG.rig_shade(P["meshes"] if part != "head" else P["meshes"], F["meta"]["rig"], hu, st.light)
        if g is not None and not g.is_empty:
            s = g.intersection(poly.buffer(-.15)).buffer(0)
            s = s.buffer(hu * .03).buffer(-hu * .06).buffer(hu * .03)
            if s.geom_type != "Polygon": s = unary_union([FG._organic(q, hu, .07) for q in getattr(s, "geoms", [s]) if q.area > (hu * .05) ** 2])
            else: s = FG._organic(s, hu, .07)
            if s is not None and not s.is_empty:
                OPS.put_item(st, L, OF._shape_item(st, f"{iid}_shade", s, op["shade"], {"owner": iid, "figure": name}))
    st.op_info["item"] = iid


def _emit_stroke(st, L, iid, runs, color, spec):
    import ops as OPS
    runs = [r for r in runs if r and len(r["points"]) >= 2]
    if not runs: return None
    sp = dict(spec, centreline=[{"points": r["points"], "widths": r["widths"]} for r in runs], color=color)
    it = OPS.gen_stroke(st, sp, L, iid)
    OPS.put_item(st, L, it)
    return it


def _resampled(coords, spacing):
    from core import pen
    pts, _ = pen.resample([tuple(c) for c in coords], spacing)
    return [tuple(map(float, p)) for p in pts]


def _grid_samples(coords, spacing):
    """samples of a closed ring chosen by world position (the vertex that enters each grid cell), not by arc length from wherever the ring starts: editing one limb moves the samples
    near that limb and leaves the rest of the silhouette exactly where it was (body_lines jittered everywhere on an arm edit before this)."""
    out = []; last = None
    for x, y in coords:
        cell = (math.floor(x / spacing), math.floor(y / spacing))
        if cell != last: out.append((float(x), float(y))); last = cell
    if len(out) > 2 and out[0] != out[-1]: out.append(out[0])
    return out


def _run(coords, w0, spacing, taper=True, light=None, heavy=False, resample=True):
    from core import pen
    pts = _resampled(coords, spacing) if resample else [tuple(map(float, c)) for c in coords]
    if len(pts) < 2: return None
    n = len(pts); t = np.linspace(0, 1, n)
    env = np.minimum(1.0, np.minimum(t, 1 - t) / .14) ** .9 if taper else np.ones(n)
    env = .22 + .78 * env if taper else env
    w = w0 * env
    if light is not None and heavy:   # heavier on the shadow side of the form (bodies.md section 11 outer weight; ink notes): outward normal against the light
        arr = np.asarray(pts); d = np.gradient(arr, axis=0); nrm = np.c_[d[:, 1], -d[:, 0]]; ln = np.hypot(*nrm.T) + 1e-9; nrm = nrm / ln[None].T
        c = arr.mean(axis=0); s_ = np.sign(np.einsum("ij,ij->i", nrm, arr - c)); nrm = nrm * s_[:, None]
        L_ = np.asarray(light, float); shade = np.clip(np.einsum("ij,j->i", nrm, -L_) * -1, -1, 1)
        w = w * (1.0 + .28 * np.clip(shade, 0, 1))
    return {"points": [list(p) for p in pts], "widths": [float(x) for x in w]}


def h_body_lines(st, op, oid):
    import ops as OPS, figure as FG
    from core import pen
    name = op["figure"]; F = _F(st, name); rig = F["meta"]["rig"]; hu = F["meta"]["hu"]; base = op.get("base") or name
    over = op.get("parts") or {}; R = FG.rig_parts(F, over); parts = dict(R["parts"]); order = [p for p in R["order"] if p not in (op.get("skip") or ())]
    built = F.get("rig_built") or {}
    for k, v in built.items():
        if k in parts: parts[k] = v   # the geometry actually drawn (a body_part override changed it)
    L = OPS.ensure_layer(st, op.get("layer", "body"), "vector"); color = op.get("line", "ink")
    W = st.weights["inner"] * .72 * float(op.get("weight", 1.0)); light = st.light
    whole = unary_union([parts[p]["poly"] for p in order if parts[p]["poly"] is not None]).buffer(0)
    whole_solid = whole.buffer(.25).buffer(-.25)
    # outer silhouette, including the gaps (arm against the waist etc.)
    runs = []
    rings = [whole_solid.exterior] + list(whole_solid.interiors) if whole_solid.geom_type == "Polygon" else [p.exterior for p in whole_solid.geoms]
    for r_ in rings:
        coords = list(r_.coords)
        if len(coords) >= 8:
            sp = _run(_grid_samples(coords, max(.4, hu * .02)) if st.engine_level >= 2 else coords, W * 1.28, max(.4, hu * .02), taper=False, light=light, heavy=True, resample=st.engine_level < 2)
            if sp: runs.append(sp)
    if runs: _emit_stroke(st, L, f"{base}_outline", runs, color, {"weight": None, "body": name})
    # interior lines: each part's boundary inside the silhouette, minus what a nearer part hides, minus the lost-edge disc at its own joint
    nearer = {}
    acc = None
    for p in reversed(order):
        nearer[p] = acc; g = parts[p]["poly"]
        acc = g if acc is None else unary_union([acc, g])
    inner = whole.buffer(-max(.2, W * .55))
    interior = []
    j3 = rig["joints3d"]
    def disc(xyz, r):
        xy, _ = FG._project_mesh(np.asarray(xyz, float)[None, None], rig, hu); return Point(xy[0, 0]).buffer(r * hu, 12)
    near_map = {rig["near"]: "n", rig["far"]: "f"}
    for p in order:
        P = parts[p]
        g = P["poly"].buffer(0)
        bnd = LineString(g.exterior.coords)
        kept = bnd.intersection(inner)
        if nearer[p] is not None: kept = kept.difference(nearer[p].buffer(.5))
        if P.get("joint") and p != "torso":
            jn = P["joint"]
            r = float(P.get("joint_r", .45)) * (.75 if p.startswith("arm") else .55)
            if jn in j3 and P["kind"] in ("arm", "leg"): kept = kept.difference(disc(j3[jn], r))
            if p == "neck":     # the neck's lower edge is hidden under the collar: keep only the run above the neck joint (a neck that ends in a box is the classic miss)
                nk, ch = np.asarray(F["joints"]["neck"], float), np.asarray(F["joints"]["chin"], float); up = ch - nk; lh = float(np.hypot(*up)) or 1.0; up /= lh; side_ = np.array([-up[1], up[0]]); big = 8 * hu
                keep = Polygon([tuple(nk + side_ * big + up * lh * .04), tuple(nk - side_ * big + up * lh * .04), tuple(nk - side_ * big + up * big), tuple(nk + side_ * big + up * big)])
                kept = kept.intersection(keep).difference(disc(j3["chin"], .12))
            if p == "head": kept = kept.difference(disc(j3["chin"], .1))
        extra = []
        if P["kind"] in ("arm", "leg"):   # overlap inside a chain: where one bone passes in front of the other, the near bone's edge shows (foreshortened forearm, folded knee)
            a_key, b_key = ("upper", "forearm") if P["kind"] == "arm" else ("thigh", "calf")
            lo = P["lofts"]; xy_a, za = FG._project_mesh(lo[a_key], rig, hu); xy_b, zb = FG._project_mesh(lo[b_key], rig, hu)
            pa = FG._hull_union(xy_a); pb = FG._hull_union(xy_b)
            if pa is not None and pb is not None:
                front = (pb, pa) if float(zb.mean()) >= float(za.mean()) else (pa, pb)
                near_g, far_g = front
                joint_name = ("el_" if P["kind"] == "arm" else "kn_") + P["side"]
                inner_b = LineString(near_g.exterior.coords).intersection(g.buffer(-max(.3, W))).difference(disc(j3[joint_name], .28))
                inner_b = inner_b.intersection(far_g.buffer(.6))
                if nearer[p] is not None: inner_b = inner_b.difference(nearer[p].buffer(.5))
                extra += _geom_lines(inner_b)
        seg = _geom_lines(kept) + extra
        merged = _geom_lines(linemerge(MultiLineString(seg))) if seg else []
        L0 = max(1.2, hu * .05)
        interior += [(m_, p) for m_ in merged if m_.length >= L0]
    runs_i = {}
    for m_, p in interior:
        sp = _run(list(m_.coords), W * .85, max(.4, hu * .02), taper=True)
        if sp: runs_i.setdefault(p, []).append(sp)
    for p, rr in runs_i.items():
        _emit_stroke(st, L, f"{base}_{p}_line", rr, color, {"weight": None, "body": name, "entity": f"{name}.{p}", "role": "line"})
    # muscle landmarks: only forms facing the viewer and not hidden by nearer forms (comics surface_landmarks; bodies.md 5.3 group rule: slim/comic figures only group 1)
    if op.get("marks", True):
        marks = _surface_marks(F, parts, rig, hu)
        S = rig["surface"]; made = 0; runs_m = []
        for run in marks:
            pts, grp = run["pts"], run["group"]
            if grp == 2 and S["muscle"] < .4: continue
            if grp == 3 and S["muscle"] < .75: continue
            ln = LineString(pts)
            near_g = nearer[run["part"]]
            if near_g is not None: ln = ln.difference(near_g.buffer(.4))
            ln = ln.intersection(whole.buffer(-.3))
            for seg in _geom_lines(ln):
                if seg.length >= max(1.2, hu * .05):
                    sp = _run(list(seg.coords), W * .6, max(.4, hu * .03), taper=True)
                    if sp: runs_m.append(sp); made += 1
        if runs_m: _emit_stroke(st, L, f"{base}_marks", runs_m, color, {"weight": None, "body": name, "entity": name, "role": "detail"})
    st.op_info.update({"lines": len(interior)})


def _visible_run(pts, zs):
    """keep the part of a polyline on the visible (front) half of its form: zs > 0 means toward the viewer from the ring axis"""
    keep = []; cur = []
    for p, z in zip(pts, zs):
        if z > 0: cur.append(p)
        else:
            if len(cur) >= 2: keep.append(cur)
            cur = []
    if len(cur) >= 2: keep.append(cur)
    return keep


def _surface_marks(F, parts, rig, hu):
    import figure as FG
    T = parts["torso"]["meshes"][0]; n_ = T.shape[0]
    u_of = lambda i: i / 9     # stations are indexed in figure.rig_parts (10 named stations, densified by _interp_stations)
    out = []
    def arc(part, mesh, uvs, group):
        pts = [FG.rig_surface_mark(mesh, u, th, rig, hu)[0] for u, th in uvs]; pts = np.asarray(pts).tolist()
        out_z = []
        for u, th in uvs:
            xy, z = FG.rig_surface_mark(mesh, u, th, rig, hu); out_z.append(z)
        cz = float(np.mean(np.asarray(mesh).reshape(-1, 3)[:, 2])) * 0.0
        for run in _visible_run(pts, [z - _ring_axis_depth(mesh, u, rig) for (u, _), z in zip(uvs, out_z)]):
            out.append({"pts": run, "group": group, "part": part})
    S = rig["surface"]
    # clavicles: notch -> shoulder, on the clavicle ring (comics p41, bones that show)
    u8 = u_of(8)
    for sgn in (1, -1):
        arc("torso", T, [(u8 - .02, (90 - sgn * d) % 360) for d in np.linspace(15, 74, 9)], 1)   # the clavicles stop short of the centre: the sternal notch is a gap, not a line across the neck
    # pectoral lower edge / bust underline arcs (group 1 on muscular, bust underline always)
    u5 = u_of(5.6)
    for sgn in (1, -1):
        if S.get("bust", 0) > 0:
            arc("torso", T, [(u_of(5.7), (90 - sgn * d) % 360) for d in np.linspace(14, 58, 9)], 1)
        else:
            arc("torso", T, [(u_of(6.1) - (d / 90) * .08, (90 - sgn * d) % 360) for d in np.linspace(4, 62, 9)], 2)
    # sternum, rib bottom, rectus, navel, iliac V (bodies.md 5.3; comics landmarks ab_line, navel, asis)
    arc("torso", T, [(u, 90) for u in np.linspace(u_of(7.9), u_of(6.3), 6)], 2)
    arc("torso", T, [(u_of(4.9), 90 - d) for d in np.linspace(-40, 40, 12)], 2)
    arc("torso", T, [(u, 90) for u in np.linspace(u_of(4.5), u_of(2.8), 6)], 3)
    arc("torso", T, [(u_of(3.2), 90 + d) for d in (-3, -1, 0, 1, 3)], 2)   # navel
    for sgn in (1, -1):
        arc("torso", T, [(u, (90 - sgn * d) % 360) for u, d in [(u_of(3.5), 66), (u_of(3.0), 50), (u_of(2.4), 30), (u_of(1.6), 12)]], 2)
    # back cues
    arc("torso", T, [(u_of(u), 270) for u in np.linspace(8.5, 3.5, 12)], 1)   # spine furrow
    for sgn in (1, -1):
        arc("torso", T, [(u_of(u), (270 + sgn * a) % 360) for u, a in [(7.7, 16), (7.2, 34), (6.4, 40), (5.8, 26)]], 1)   # scapula
    # knees and elbows: patella arc on the thigh's distal end, biceps and calf separations
    for side in ("l", "r"):
        leg = parts[f"leg_{side}"]; th = leg["lofts"]["thigh"]; ca = leg["lofts"]["calf"]
        arc(f"leg_{side}", th, [(.965, 90 + d) for d in np.linspace(-44, 44, 7)], 1)       # patella: one soft arc below the kneecap (book joints are simple blocks, [B] p28)
        arc(f"leg_{side}", th, [(u, 90 + 42) for u in np.linspace(.5, .9, 6)], 3)
        arc(f"leg_{side}", ca, [(u, 300) for u in np.linspace(.06, .55, 6)], 2)
        arm = parts[f"arm_{side}"]; ua = arm["lofts"]["upper"]
        arc(f"arm_{side}", ua, [(u, 40) for u in np.linspace(.3, .75, 6)], 3)
    return out


def _ring_axis_depth(mesh, u, rig):
    import figure as FG
    M = np.asarray(mesh); n = M.shape[0]; i = max(0, min(n - 1, int(round(float(u) * (n - 1)))))
    c = M[i].mean(axis=0)
    R = FG._Rx(rig["camera"]["pitch"]); return float((R @ c)[2])


def h_rig_guide(st, op, oid):
    import construct as CT, ops as OPS, ops_fig as OF
    name = op["figure"]; F = _F(st, name)
    L = OPS.ensure_layer(st, op.get("layer", "rig"), "guide")
    built = _parts_for(F, op.get("parts") or {})
    pieces = CT.construct_rig(F, built, set(op.get("show") or ("line", "secondary", "joints", "rings", "contact")))
    iid = op.get("id") or st.new_item_id(f"rig_{name}")
    OPS.put_item(st, L, {"id": iid, "kind": "guide", "spec": {k: v for k, v in op.items() if k not in ("op", "layer", "id")}, "pieces": pieces, "centre": None, "geom": None})
    st.op_info["guide"] = iid


HANDLERS = {"body": h_body, "body_part": h_body_part, "body_lines": h_body_lines, "rig_guide": h_rig_guide}
