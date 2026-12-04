"""garment ops (Phase 8): a garment built from the body surface, drawn as one recipe of ordinary items. See garment.py for the model.

 garment      {"figure", "type", "id", ...}   a structured garment: panels, seams, closures, hems, lining, folds, shading and contours from one spec
 torso_guide  {"figure"}                      chest and torso construction overlay: rib rings, sternum centre line, chest forms (apex and attachment)
Items are named {id} (the bodice, or the skirt of a skirt), {id}_{tube}, {id}_{tube}_shade, {id}_lining_{tube}, {id}_lines, {id}_seams, {id}_folds, {id}_neckline, {id}_hem...
Nothing here is a raster. `update` on the op (or on the {id} item) re-derives everything, because every shape is a function of the rig and the spec.
"""
import json
import numpy as np
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import linemerge, unary_union
import garment as G
import figure as FG
from core import BadOp, pen, raw_items

OP_DOC = r"""
GARMENT (Phase 8: structured garments built from the body surface; figure needs a "rig")
 garment    {"figure": "a", "id": "dress1", "type": "dress|tee|blouse|tunic|shirt_dress|skirt|pencil_skirt|trousers|coat|corset|robe|cuirass", "layer": "costume",
             "fill": "cloth", "shade": "cloth.shadow", "lining": "cloth.lining", "line": "ink", "fit": "tight|fitted|shirt|loose|coat|corset|armor", "material": "cotton|twill|knit|wool|silk|sheer|leather|metal",
             "ease": hu, "thickness": hu, "stiffness": 0..1, "stretch": 0..1,
             "neckline": {"shape": "crew|scoop|v|square|boat|halter|sweetheart|high", "depth": hu_below_sternal_notch, "width": 0..1 along the shoulder, "back": hu},
             "sleeves": "none|cap|short|elbow|three_q|long" or {"kind": ..., "frac": 0..2, "cuff": hu}, "armhole": {"depth", "width"}, "collar": {"kind", "height"}, "hem": {"to": landmark} or {"H": frac},
             "waist": {"seam": "waist|underbust", "cinch": bool}, "skirt": {"to": "mini|thigh|mid_thigh|knee|midi|ankle|floor|H", "H", "flare": deg, "pleats": {"n"}, "slit": {...}}, "closure": {"kind": "buttons|zip|laces|wrap", "at": "cf|cb|side", "n"},
             "tucked": bool, "over": ["earlier_garment_id", ...], "ornaments": [{"kind", "below", "r"}], "pattern": {"kind": "dots|stars", "region": "panel|neckline|hem", "tube", "step_theta", "step_u"}, "chest": {"support", "compress"}}
            the whole drawing is one op: `easel.py update DOC dress1 '{"neckline": {"depth": .5}}'` moves the neckline, bodice, shading and trim together; a pose or body edit on the figure op re-fits it the same way. Check codes: GARMENT_*.
 torso_guide {"figure": "a", "layer": "rig"}   rib rings, sternum centre line following the pose, chest apexes and their attachment to the rib cage
"""


def _F(st, name):
    F = getattr(st, "figures", {}).get(name)
    if F is None or F.get("meta", {}).get("rig") is None: raise BadOp(f"no rigged figure '{name}'", 'draw it first with {"op": "figure", "name": ..., "rig": {...}}')
    st.dolls[name]    # recorded read: garments depend on the pose
    return F


def _find(st, iid):
    try: return st.find_item(iid)[1]
    except Exception: return None


def _body_over(st, F):
    """the body op's part overrides, read through the items so a body edit reaches the garment"""
    base = F.get("body_id") or None; over = {}
    if not base: return over
    for p in ("torso", "neck", "head", "arm_l", "arm_r", "leg_l", "leg_r"):
        it = _find(st, f"{base}_{p}")
        if it is None: continue
        s = it.get("spec") or {}
        d = {k: s[k] for k in ("scale", "muscle", "fat", "flex") if s.get(k) is not None}
        if d: over[p] = d
    return over


def _color(st, name, fallback=None):
    try: st.color(name); return name
    except Exception: return fallback


def _clean(g):
    if g is None or g.is_empty: return None
    if g.geom_type == "GeometryCollection":
        ps = [q for q in g.geoms if q.geom_type in ("Polygon", "MultiPolygon")]
        g = unary_union(ps) if ps else None
    if g is None or g.is_empty: return None
    return g.buffer(0)


def _organic(g, hu, sigma, min_side=.12):
    """smooth shading patches along arclength so the surface cells never show as steps; small crumbs are dropped"""
    if g is None or g.is_empty: return None
    gs = [g] if g.geom_type == "Polygon" else [q for q in g.geoms if q.geom_type == "Polygon"]
    out = []
    for q in gs:
        if q.area < (hu * min_side) ** 2: continue
        r = FG._organic(q.buffer(hu * .02).buffer(-hu * .02), hu, sigma)
        if r is not None and not r.is_empty: out.append(r.buffer(0))
    return _clean(unary_union(out)) if out else None


def _lines(g):
    if g is None or g.is_empty: return []
    if g.geom_type == "LineString": return [g]
    if g.geom_type == "MultiLineString": return list(g.geoms)
    return [q for q in getattr(g, "geoms", []) if q.geom_type == "LineString"]


def _rings(g):
    if g is None or g.is_empty: return []
    gs = [g] if g.geom_type == "Polygon" else [q for q in g.geoms if q.geom_type == "Polygon"]
    out = []
    for p in gs: out += [p.exterior] + list(p.interiors)
    return out


def _resample(coords, spacing):
    pts, _ = pen.resample([tuple(c) for c in coords], spacing)
    return [tuple(map(float, p)) for p in pts]


def _run(coords, w0, spacing, taper=True):
    pts = _resample(coords, spacing)
    if len(pts) < 2: return None
    n = len(pts); t = np.linspace(0, 1, n)
    env = (np.minimum(1.0, np.minimum(t, 1 - t) / .15) ** .85) * .78 + .22 if taper else np.ones(n)
    return {"points": [list(p) for p in pts], "widths": [float(x) for x in w0 * env]}


def _emit(st, L, iid, runs, color, extra=None):
    import ops as OPS
    runs = [r for r in runs if r and len(r["points"]) >= 2]
    if not runs: return None
    sp = dict({"weight": None, "centreline": [{"points": r["points"], "widths": r["widths"]} for r in runs], "color": color}, **(extra or {}))
    it = OPS.gen_stroke(st, sp, L, iid); OPS.put_item(st, L, it); return it


def _fill(st, L, iid, geom, fill, spec, extra=None):
    import ops as OPS, ops_fig as OF
    it = OF._shape_item(st, iid, geom, fill, spec, extra); OPS.put_item(st, L, it); return it


def _order_key(m, t):
    rank = {"skirt": 0, "torso": 1, "collar": 4}.get(t.name, 3)
    return (m.body.order.index(t.part) if t.part in m.body.order else 0, rank)


def _disc_uv(t, c, r_u, n=14):
    """a small circle in surface coordinates, so it foreshortens with the surface"""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    d = np.c_[np.cos(th) * r_u * 8.0, np.sin(th) * r_u]   # theta scale: ~ 8 deg per 1 unit of u scale near the torso (estimated, about 1 hu radius and 1.5 hu tall surface)
    uv = np.asarray(c, float)[None] + d
    xy, z, f = t.map2(uv)
    if f.mean() < .6: return None
    return Polygon(xy).buffer(0)


def h_garment(st, op, oid):
    import ops as OPS
    name = op["figure"]; F = _F(st, name); base = op.get("id") or f"{name}_{op.get('type', 'garment')}"
    gop = dict(op, id=base)
    over = _body_over(st, F)
    clouds = []
    for pid in (op.get("over") or []):
        it = _find(st, pid)
        if it is None: raise BadOp(f"garment '{base}' is over '{pid}', which is not in the drawing", "draw the inner layer first, or drop it from \"over\"")
        data = (it.get("garment") or {})
        if data.get("cloud") is not None: clouds.append(data["cloud"])
    M = G.build(F, gop, over, clouds)
    L = OPS.ensure_layer(st, op.get("layer", "costume"), "vector")
    body = M.body; hu = body.hu
    fill = op.get("fill", "cloth"); shade = op.get("shade", f"{fill}.shadow"); line = op.get("line", "ink")
    shade = _color(st, shade, fill); deep = _color(st, op.get("deep", f"{fill}.deep"), None); lining = _color(st, op.get("lining", f"{fill}.lining"), shade)
    col_line = _color(st, op.get("line_seam", f"{fill}.line"), line); col_fold = _color(st, op.get("fold_line", f"{fill}.fold"), shade)
    W = st.weights["inner"] * .68 * float(op.get("weight", 1.0))
    # entities
    decl = []
    entity = f"{name}.{base}"
    fig_ent = name if name in (getattr(st, "entities", {}) or {}) else None
    decl.append(dict(op="entity", id=entity, kind="garment", name=base, attrs={"recipe": "garment", "type": M.g["type"]}, **({"parent": fig_ent} if fig_ent else {})))
    for sub in decl: OPS.apply(st, sub, oid)     # entities first: items created by this op then belong to the garment op itself, so `update` can address the garment by its item id
    made, shade_items = [], []
    def link_all(items, ent, role):
        if not items: return
        import scene as SC
        SC.ensure(st, ent, oid)
        for i in items:     # direct links: a nested `link` op would re-mark the items as drawn by it, and `update DOC <item id>` could no longer reach the garment op
            if _find(st, i) is not None: SC.add_link(st, ent, i, role, None, oid)
    # occluders per body part: nearer parts drawn on the body layer stay in front of this tube
    p_poly = {p: body.parts[p]["poly"] for p in body.order}
    def nearer(t):
        if t.part not in body.order: return None
        ps = [p for p in body.order[body.order.index(t.part) + 1:] if p not in t.encloses and p_poly[p] is not None]
        if t.name == "skirt":
            # arms hang outside a skirt unless they are behind the back: the cloth is pushed by the hand, not painted over it
            for s_ in ("l", "r"):
                p = f"arm_{s_}"
                wr_z = body.project(body.j3[f"wr_{s_}"][None])[1].ravel()[0]; pv_z = body.project(body.j3["pelvis"][None])[1].ravel()[0]
                if p not in ps and wr_z >= pv_z - .25 and p_poly[p] is not None: ps.append(p)
        return unary_union([p_poly[p] for p in ps]) if ps else None
    tubes = sorted(M.tubes, key=lambda t: (999, 4) if t.name == "collar" and st.engine_level >= 2 else _order_key(M, t))     # level 2: a collar stands over the torso opening it finishes
    whole_body = unary_union([p_poly[p] for p in body.order if p_poly[p] is not None]).buffer(.05)
    built = {}
    # first pass: geometry for all tubes, so occlusion between tubes is known before any drawing
    for t in tubes:
        reg = unary_union([p["region"] for p in M.panels[t.name]])
        front = t.poly(reg, t.front, smooth=hu * .006)
        if front is None: continue
        nr = nearer(t)
        vis = _clean(front.difference(nr.buffer(.1))) if nr is not None else front
        if vis is None: continue
        built[t.name] = dict(tube=t, region=reg, front=front, vis=vis, nearer=nr)
    names = [t.name for t in tubes if t.name in built]
    for idx, nm in enumerate(names):
        built[nm]["above"] = unary_union([built[k]["vis"] for k in names[idx + 1:]]) if idx + 1 < len(names) else None
    # lining first (the inside of the back seen through the opening)
    for nm in names:
        b = built[nm]; t = b["tube"]
        back = t.poly(b["region"], t.back(), smooth=hu * .006)
        if back is None: continue
        if t.name == "skirt" and float(M.g.get("_axis_v", 1.0)) < .6: continue    # a skirt lying across the lap shows no inside
        ln = _clean(back.difference(whole_body).difference(b["front"].buffer(.2)))
        if ln is None or ln.area < hu * hu * .004: continue
        iid = f"{base}_lining_{nm}"
        _fill(st, L, iid, ln, lining, {"figure": name, "owner": base, "garment": base})
        made.append((iid, "lining"))
    # panel fills and shading, far to near
    base_item = None
    for nm in names:
        b = built[nm]; t = b["tube"]
        iid = base if (nm == "torso" or (base_item is None and "torso" not in built)) else f"{base}_{nm}"
        it = _fill(st, L, iid, b["vis"], fill, {"figure": name, "garment": base, "tube": nm})
        b["item"] = iid
        if base_item is None: base_item = it
        made.append((iid, "base"))
        tilt = .3 if t.name == "skirt" and float(M.g.get("_axis_v", 1.0)) < .6 else 0.0     # a lap seen end-on: foreshortened cells all read as turned away; hold the shade back so it stays a form, not a dark ball
        mask = t.front & t.shade_mask(st.light, float(op.get("term", .1)) - tilt)
        sh = t.poly(b["region"], mask, smooth=hu * .03)
        if sh is not None:
            s = sh.intersection(b["vis"].buffer(-.15)); s = _clean(s)
            if s is not None:
                s = _organic(s, hu, .08)
                if s is not None:
                    s = _clean(s.intersection(b["vis"]))
                    if s is not None and s.area > hu * hu * .005:
                        _fill(st, L, f"{iid}_shade", s, shade, {"figure": name, "garment": base, "owner": iid, "tube": nm}); made.append((f"{iid}_shade", "shade"))
        if deep:
            mask2 = t.front & t.shade_mask(st.light, float(op.get("term", .1)) - .35)
            sh2 = t.poly(b["region"], mask2, smooth=hu * .03)
            if sh2 is not None:
                s2 = _organic(sh2, hu, .09, min_side=.3)     # deep shade only as real patches: a small dark island reads as a dot on the cloth, or worse, as a drawn circle on the chest
                if s2 is not None:
                    s2 = _clean(s2.intersection(b["vis"].buffer(-.2)))
                    if s2 is not None and s2.area > hu * hu * .004:
                        _fill(st, L, f"{iid}_deep", s2, deep, {"figure": name, "garment": base, "owner": iid, "tube": nm}); made.append((f"{iid}_deep", "shade"))
    # waistband, sash and cuff bands: a band in surface coordinates, drawn over its tube
    bands = []
    for nm in names:
        b = built[nm]; t = b["tube"]
        if t.name.startswith("sleeve") and getattr(t, "cuff_u", None) is not None:
            bands.append((f"{base}_{nm}_cuff", t, G.rect(G.TH0, G.TH0 + 360, t.cuff_u, 1.0).intersection(b["region"])))
    if "skirt" in built and (M.g.get("waist") or {}).get("seam") and not M.t_exists("torso"):
        t = built["skirt"]["tube"]; bands.append((f"{base}_waistband", t, G.rect(G.TH0, G.TH0 + 360, 0.0, float(M.g.get("waistband_u", .05)))))
    if (M.g.get("collar") or {}).get("kind") == "lapel" and "torso" in built:
        hc = float(M.g["collar"].get("height", .2)) / max(1.0, body.s_n)
        rg = M.lapel_region(hc).intersection(built["torso"]["region"])
        bands.append((f"{base}_lapel", built["torso"]["tube"], rg))
    if M.g.get("torso_only_below_waist") and "torso" in built:
        t = built["torso"]["tube"]; uw = M.u_waist; bands.append((f"{base}_waistband", t, G.rect(G.TH0, G.TH0 + 360, uw - .03, uw)))
    if M.g.get("sash") and "torso" in built and M.u_waist is not None:
        t = built["torso"]["tube"]; hw = float(M.g["sash"].get("width", .28)); du = hw / max(1.0, body.s_i[-1]) / 2
        bands.append((f"{base}_sash", t, G.rect(G.TH0, G.TH0 + 360, M.u_waist - du, M.u_waist + du)))
    band_polys = {}
    for iid, t, rg in bands:
        pg = t.poly(rg, t.front, smooth=hu * .004)
        if pg is None: continue
        ab = built[t.name].get("above")
        nr = built[t.name]["nearer"]
        if nr is not None: pg = pg.difference(nr.buffer(.1))
        if ab is not None: pg = pg.difference(ab.buffer(.1))
        pg = _clean(pg)
        if pg is None: continue
        c_ = op.get("band_fill") if "sash" not in iid else op.get("sash_fill", op.get("band_fill"))
        _fill(st, L, iid, pg, c_ or (shade if c_ is None else c_), {"figure": name, "garment": base, "tube": t.name, "band": True})
        made.append((iid, "detail")); band_polys[iid] = pg
    # ---- line work: contour runs, seams, folds, edge marks
    whole = unary_union([built[k]["vis"] for k in names]).buffer(0) if names else None
    runs = []; hu02 = max(.4, hu * .02)
    outer = whole.buffer(.25).buffer(-.25) if whole is not None else None
    for r_ in _rings(outer):
        coords = list(r_.coords)
        if len(coords) >= 6:
            sp = _run(coords, W * 1.1, hu02, taper=False)
            if sp: runs.append(sp)
    inner_runs = []
    inner_clip = whole.buffer(-max(.25, W * .5)) if whole is not None else None
    for nm in names:
        b = built[nm]; bnd = LineString(_rings(b["vis"])[0].coords) if b["vis"].geom_type == "Polygon" else MultiLineString([list(r.coords) for r in _rings(b["vis"])])
        kept = bnd.intersection(inner_clip)
        if b.get("above") is not None: kept = kept.difference(b["above"].buffer(.4))
        if M.g.get("trousers") and nm == "torso":    # the seat flows into the legs: the lower edge of the torso tube is not a contour
            legs_ = [built[k]["vis"] for k in names if k.startswith("leg_")]
            if legs_: kept = kept.difference(unary_union(legs_).buffer(.6))
        others = [built[k]["vis"].boundary for k in names if k != nm]
        join = unary_union(others).buffer(.8) if others else None     # an edge lying along another tube's edge is a seam (drawn from the surface curve), not a contour: drawing both doubled the waist line
        merged = _lines(linemerge(kept)) if kept.geom_type == "MultiLineString" else _lines(kept)
        for m_ in merged:
            for r_ in _lines(m_.difference(join) if join is not None else m_):
                if r_.length >= max(1.2, hu * .05):
                    sp = _run(list(r_.coords), W * .8, hu02)
                    if sp: inner_runs.append(sp)
    _emit(st, L, f"{base}_lines", runs + inner_runs, line, {"figure": name, "garment": base}); made.append((f"{base}_lines", "line"))
    # seams, darts, closures, folds: surface curves, visible runs only
    def vis_runs(uv, t, min_len=1.2):
        out = []
        pts = np.asarray(uv, float)
        fine = _densify(pts, .004)
        for r in t.line(fine):
            ln = LineString(r)
            if t.name in built:
                if built[t.name].get("above") is not None: ln = ln.difference(built[t.name]["above"].buffer(.2))
                if built[t.name]["nearer"] is not None: ln = ln.difference(built[t.name]["nearer"].buffer(.3))
            out += [q for q in _lines(ln) if q.length >= min_len]
        return out
    seam_runs = []
    for sm in M.seams:
        t = next((q for q in tubes if q.name == sm["tube"]), None)
        if t is None or t.name not in built: continue
        if sm["kind"] == "armhole" and not (M.g.get("sleeves") not in (None, "none")): continue
        for q in vis_runs(sm["uv"], t):
            sp = _run(list(q.coords), W * float(sm.get("w", .7)), hu02)
            if sp: seam_runs.append(sp)
    _emit(st, L, f"{base}_seams", seam_runs, col_line, {"figure": name, "garment": base}); made.append((f"{base}_seams", "detail"))
    fold_runs = []
    for fd in M.folds:
        t = next((q for q in tubes if q.name == fd["tube"]), None)
        if t is None or t.name not in built: continue
        for q in vis_runs(fd["uv"], t):
            q = q.intersection(built[t.name]["vis"].buffer(-.2))
            for q2 in _lines(q):
                if q2.length >= max(1.2, hu * .06):
                    sp = _run(list(q2.coords), W * .55, hu02)
                    if sp: fold_runs.append(sp)
    _emit(st, L, f"{base}_folds", fold_runs, col_fold, {"figure": name, "garment": base}); made.append((f"{base}_folds", "detail"))
    # neckline and hem edges (the portrait's dress_trim, generalised): the actual top edge of the torso cloth, drawn as one curve
    neck_scr, hem_scr, data_extra = [], [], {}
    if "torso" in built and not M.g.get("torso_only_below_waist"):
        t = built["torso"]["tube"]
        ths = np.linspace(2, 178, 89); uv = np.c_[ths, [M.u_top_fn(float(x)) for x in ths]]
        nk = []
        for r in t.line(uv):
            nk.append(r)
        nk = sorted(nk, key=lambda r: -len(r))
        neck_scr = nk[0] if nk else []
        if neck_scr:
            ln = LineString(neck_scr).intersection(built["torso"]["vis"].buffer(.9))   # the edge ends where the bodice ends: past the armhole it would run over the sleeve head
            nr = built["torso"]["nearer"]
            if nr is not None: ln = ln.difference(nr.buffer(.3))
            if built["torso"].get("above") is not None: ln = ln.difference(built["torso"]["above"].buffer(.3))
            trim = [q for q in _lines(ln) if q.length > 1.5]
            data_extra["trim"] = trim
            if op.get("trim", True) and trim:
                edge_runs = [_run(list(q.coords), W * float(op.get("trim_w", 1.0)), hu02) for q in trim]
                _emit(st, L, f"{base}_neckline", edge_runs, op.get("trim_color", line), {"figure": name, "garment": base}); made.append((f"{base}_neckline", "trim"))
    edge_runs = []
    for key, e in M.edges.items():
        t = next((q for q in tubes if q.name == e["tube"]), None)
        if t is None or t.name not in built: continue
        for q in vis_runs(e["uv"], t, min_len=hu * .35):      # a hem seen edge-on can leave a tiny run at the turn of the ring: not a hem
            sp = _run(list(q.coords), W * .9, hu02)
            if sp: edge_runs.append(sp)
    if edge_runs: _emit(st, L, f"{base}_hem", edge_runs, line, {"figure": name, "garment": base}); made.append((f"{base}_hem", "detail"))
    # closures and ornaments
    deco = []; marks_scr = []
    for cl in M.closures:
        if not cl.get("marks"): continue
        t = built["torso"]["tube"]
        for th, u in cl["marks"]:
            pg = _disc_uv(t, (th, u), .02)
            if pg is not None and not pg.is_empty:
                occ = built["torso"]["nearer"]
                if occ is not None and occ.buffer(.3).contains(pg.centroid): continue
                deco.append(pg); marks_scr.append((pg.centroid.x, pg.centroid.y))
    for om in M.ornaments:
        t = built["torso"]["tube"]
        pg = _disc_uv(t, om["uv"], om["r"] / max(.5, float(body.s_i[-1])) * 1.0, 18)
        if pg is not None: deco.append(pg); marks_scr.append((pg.centroid.x, pg.centroid.y)); data_extra.setdefault("ornaments", []).append([pg.centroid.x, pg.centroid.y])
    pat = getattr(M, "pattern", None)
    pat_g = []
    if pat and pat["tube"] in built:
        t = built[pat["tube"]]["tube"]
        for uv in pat["marks"]:
            pg = _disc_uv(t, uv, pat["r"] / max(.5, float(body.s_i[-1])), 12)
            if pg is not None: pat_g.append(pg)
        pat_u = _clean(unary_union(pat_g).intersection(built[pat["tube"]]["vis"].buffer(-.2))) if pat_g else None
        if pat_u is not None:
            _fill(st, L, f"{base}_pattern", pat_u, op.get("pattern_fill", col_line), {"figure": name, "garment": base, "owner": built[pat["tube"]]["item"]}); made.append((f"{base}_pattern", "detail"))
    if deco:
        _fill(st, L, f"{base}_closure", unary_union(deco), op.get("closure_fill", col_line), {"figure": name, "garment": base}); made.append((f"{base}_closure", "detail"))
    # the contract the checks test the current items against; stored on the base item
    data = _contract(M, built, body, neck_scr, marks_scr, data_extra, op, base, F, name, over)
    (_find(st, base) or base_item)["garment"] = data
    # entities and relations
    by_role = {}
    for iid, r in made: by_role.setdefault(r, []).append(iid)
    for r, its in by_role.items(): link_all(its, entity, r)
    if f"{name}.torso" in getattr(st, "entities", {}):
        import scene as SC
        SC.relate(st, entity, "covers", f"{name}.torso", None, oid, False)
    if op.get("drape") and st.engine_level >= 2 and op.get("auto_drape", True):       # level 2: a draped garment draws its folds; a later explicit `drapery` op on it just re-issues the same items
        OPS.apply(st, {"op": "drapery", "garment": base}, oid)
    st.op_info.update({"garment": base, "tubes": M.report["tubes"], "clamped": M.report["clamped"], "report": {k: v for k, v in M.report.items() if k != "tubes"}})
    for k, v in M.report["clamped"].items():
        st.problem("GARMENT_COVERAGE_CLAMP", base, f"{k}: asked for {v['asked']}, used {v['used']}: {v['why']}", "a neckline cannot pass this line; choose a different design")


def _densify(uv, du):
    """resample a polyline in surface coordinates so its screen run bends with the surface"""
    out = [uv[0]]
    for a, b in zip(uv[:-1], uv[1:]):
        n = max(1, int(np.ceil(max(abs(b[1] - a[1]) / du, abs(b[0] - a[0]) / 2.5))))
        for k in range(1, n + 1): out.append(a + (b - a) * k / n)
    return np.asarray(out)


def _contract(M, built, body, neck_scr, marks_scr, extra, op, base, F, name, over):
    """everything the checks need to judge the CURRENT items against what was constructed: curves, the coverage region and the chest report. Pure screen coordinates and shapely."""
    t_torso = built.get("torso", {}).get("tube")
    must_parts = []
    for nm, b in built.items():
        t = b["tube"]
        mg = t.poly(b["region"], t.front)     # the cloth's own footprint: the body surface projects inside it, so measuring the body grid would claim the neck opening as covered
        if mg is None: continue
        if b.get("nearer") is not None: mg = mg.difference(b["nearer"].buffer(.3))
        mg = _clean(mg)
        if mg is not None: must_parts.append(mg)
    must = unary_union(must_parts) if must_parts else None
    # the same surface pushed out radially, for skin escaping past the cloth at the silhouette
    band = None
    if t_torso is not None:
        G2 = t_torso.P + (t_torso.P - t_torso.B) * 0 + _outward(t_torso, .18)
        bm = t_torso.poly(built["torso"]["region"], t_torso.front, grid=G2)
        # the pushed-out surface must not spill into the neck opening or an armhole: those remain intended openings
        reg_torso = built["torso"]["region"]; opening = G.rect(G.TH0, G.TH0 + 360, M.u_hem, 1.05).difference(reg_torso.buffer(.01))
        op_g = t_torso.poly(opening, np.ones_like(t_torso.front), grid=G2)     # both sides of the opening: on a turned figure the far edge of the neckline shows through it
        op_p = t_torso.poly(opening, np.ones_like(t_torso.front))    # and the opening itself on the unpushed cloth: pushing moves points toward the viewer too, which on a side view slides them across the far edge
        if bm is not None and op_g is not None: bm = bm.difference(op_g.buffer(.2))
        if bm is not None and op_p is not None: bm = bm.difference(op_p.buffer(.2))
        if bm is not None and built["torso"].get("nearer") is not None: bm = bm.difference(built["torso"]["nearer"].buffer(.3))
        band = _clean(bm)
    data = {"figure": name, "id": base, "kind": M.g["type"], "construction": M.g.get("construction", "fitted"), "hu": body.hu, "spec": dict({k: v for k, v in M.g.items() if not k.startswith("_")}, over=list(op.get("over") or [])),
            "tubes": {nm: {"item": b.get("item"), "part": b["tube"].part} for nm, b in built.items()}, "must": must, "band": band, "pose": _pose_key(F),
            "clamped": M.report["clamped"], "report": {k: v for k, v in M.report.items() if k != "clamped"}, "marks": [[round(x, 2), round(y, 2)] for x, y in marks_scr], "ornaments": extra.get("ornaments") or [],
            "nearer_torso": [p for p in body.order[body.order.index("torso") + 1:] if p in ("arm_l", "arm_r", "head", "neck")] if "torso" in body.order else [],
            "shades": [f"{b['item']}_shade" for b in built.values() if b.get("item")], "owners": {f"{b['item']}_shade": b.get("item") for b in built.values() if b.get("item")},
            "cloud": {nm: b["tube"].P.reshape(-1, 3) for nm, b in built.items()}}
    if t_torso is not None and "torso" in built:
        stern_uv = np.c_[np.full(40, G.FRONT), np.linspace(M.u_top_fn(G.FRONT), M.u_hem, 40)]
        xy, z, f = t_torso.map2(stern_uv); data["sternum"] = xy.tolist()
        dip_uv = np.array([[G.FRONT, M.u_top_fn(G.FRONT)]]); xy_d, _, _ = t_torso.map2(dip_uv); data["dip"] = xy_d[0].tolist()
        data["neck"] = [list(p) for p in neck_scr]; data["u_top_front"] = M.u_top_fn(G.FRONT); data["u_hem"] = M.u_hem
        data["dip_gap0"] = min([q.distance(Point(data["dip"])) for q in extra.get("trim") or [LineString(neck_scr or [(0, 0), (1, 1)])]]) / body.hu    # a forearm in front can hide the dip: only a change from the constructed gap is a defect
        hem_uv = np.c_[np.linspace(4, 176, 60), np.full(60, M.u_hem)]; xy_h, _, f_h = t_torso.map2(hem_uv)
        data["hem_front"] = xy_h[f_h].tolist()
        if not M.g.get("torso_only_below_waist"):
            data["apex_u"] = M.apex_u
    data["attach"] = {}
    for s in ("l", "r"):
        nm = f"sleeve_{s}"
        if nm in built:
            sxy, _ = body.project(body.j3[f"sh_{s}"][None]); vg = built[nm]["vis"]; tg = built.get("torso", {}).get("vis")
            g0 = max(vg.distance(Point(sxy[0, 0])), vg.distance(tg) if tg is not None else 0.0) / body.hu     # as constructed: a far sleeve seen side-on legitimately starts away from the hidden shoulder
            data["attach"][nm] = {"shoulder": sxy[0, 0].tolist(), "item": built[nm].get("item"), "gap0": g0}
    if body.has_bust:
        data["chest"] = [{"side": s, "apex": body.project(body.apex(s)[None])[0][0, 0].tolist(), "attached": G.chest_attached(body, *e)} for s, e in zip(("l", "r"), body.chest)]
    return data


def _outward(t, d):
    c = t.centres[:, None]; v = t.P - c; ln = np.linalg.norm(v, axis=2, keepdims=True); ln[ln < 1e-6] = 1.0
    return v / ln * d


def _pose_key(F):
    import zlib      # not hash(): that is salted per process, and a snapshot written by one process is compared in another
    return zlib.crc32(json.dumps({k: [round(float(x), 3) for x in v] for k, v in sorted(F["joints"].items())}, sort_keys=True).encode())


def h_torso_guide(st, op, oid):
    import ops as OPS
    name = op["figure"]; F = _F(st, name)
    tc = G.torso_construction(F, _body_over(st, F), op.get("chest"))
    L = OPS.ensure_layer(st, op.get("layer", "rig"), "guide")
    pieces = []
    for k, ring in tc["rings"].items():
        pieces.append((LineString(ring + ring[:1]).buffer(.3), "#3d8fd6", .8))
    pieces.append((LineString(tc["sternum"]).buffer(.45), "#d98c3d", .9))
    for c in tc["chest"]:
        pieces.append((Point(c["apex"]).buffer(1.1), "#16a085" if c["attached"] else "#ff2040", .9))
    iid = op.get("id") or st.new_item_id(f"torso_guide_{name}")
    OPS.put_item(st, L, {"id": iid, "kind": "guide", "spec": {k: v for k, v in op.items() if k not in ("op", "layer", "id")}, "pieces": pieces, "centre": None, "geom": None})
    st.op_info.update({"guide": iid, "chest": tc["chest"]})


HANDLERS = {"garment": h_garment, "torso_guide": h_torso_guide}
