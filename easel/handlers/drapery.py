"""drapery op (Phase 9): the visible drapery of a garment built with `"drape"`. Every mark is a function of the fold structures in drapery.py, read off the garment's own tubes.
 drapery {"garment": "dress1", "style"?, "density"?, "highlight"?, "hem_thick"?, "line_weight"?, "layer"?}
Items: {g}_drape_{tube}_shadow, {g}_drape_{tube}_light (shapes), {g}_drape_lines (fold lines by rank), {g}_drape_hem (hem thickness), {g}_drape_ridges (guide: ridge lines for material_pass "folds", and the plan the checks read).
Update the garment (`"drape": {"edits": [...]}`, pose or fit) and this op re-derives from it. The garment's `{g}_folds` line item already exists from the {tube, kind, uv} hook without this op."""
import math
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union
import drapery as DR
import garment as G
import figure as FG
from core import BadOp

OP_DOC = r"""
DRAPERY (Phase 9: fold families from causes; the garment needs "drape": true or {...})
 garment    + "drape": true | {"style": "graphic|anime|painted", "density": 0..1, "bow": 0..1, "seed": s,
              "edits": [{"id": "skirt.pipe.2" | "family": "pipe", "tube": "skirt", "off": bool, "theta": deg, "u": du, "depth": k, "width": k}],
              "add": [{"family": "pipe|zigzag|spiral|half_lock|diaper|inert|pull|gather|pleat", "rank": "large|medium|small", "tube", "spine": [[theta, u], ...], "width": hu, "depth": hu, "cause": {"type": "gravity|tension|compression|contact|support", "by": name}, "support": [{"kind": "seam|peak|contact|fold", "uv": [theta, u], "name"}]}],
              "families": {"pipe": {"off": bool, "depth": k, "width": k}}}
            material may also be linen or stiff. Folds displace the cloth surface, so the garment's shade, silhouette and hem change with them; seated skirts rest on the thighs and fall off the knees.
 drapery    {"garment": "g", "style"?, "density"?, "layer"?, "highlight": bool, "hem_thick": k, "line_weight": k}   shadow and highlight shapes and fold lines by rank, attached to the fold structures; hem thickness band; material_pass can read {g}_drape_ridges as "folds".
"""


def _find(st, iid):
    try: return st.find_item(iid)[1]
    except Exception: return None


def _hex(c):
    c = c.lstrip("#"); return np.array([int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def _to_hex(a):
    a = np.clip(np.asarray(a, float), 0, 1); return "#" + "".join(f"{int(round(v * 255)):02x}" for v in a)


def _mix(a, b, t):
    return _to_hex(_hex(a) * (1 - t) + _hex(b) * t)


def _resolve(st, fill, suffix, fallback):
    ref = f"{fill}.{suffix}"
    try:
        n0 = len(st.pal.problems); c = st.pal.get(ref)
        if len(st.pal.problems) > n0:
            del st.pal.problems[n0:]; return fallback
        return c
    except Exception:
        return fallback


def _body_over(st, F):
    base = F.get("body_id") or None; over = {}
    if not base: return over
    for p in ("torso", "neck", "head", "arm_l", "arm_r", "leg_l", "leg_r"):
        it = _find(st, f"{base}_{p}")
        if it is None: continue
        s = it.get("spec") or {}
        d = {k: s[k] for k in ("scale", "muscle", "fat", "flex") if s.get(k) is not None}
        if d: over[p] = d
    return over


def _order_key(M, t):
    rank = {"skirt": 0, "torso": 1, "collar": 4}.get(t.name, 3)
    return (M.body.order.index(t.part) if t.part in M.body.order else 0, rank)


def _poly(geom):
    if geom is None or geom.is_empty: return None
    if geom.geom_type in ("Polygon", "MultiPolygon"): return geom
    ps = [q for q in getattr(geom, "geoms", []) if q.geom_type in ("Polygon", "MultiPolygon")]
    return unary_union(ps) if ps else None


def _uv_poly(uv):
    try:
        p = Polygon(uv).buffer(0)
        return p if not p.is_empty else None
    except Exception:
        return None


def _visible_runs(t, uv, clip):
    """a surface curve -> screen runs that are front-facing and inside `clip`"""
    pts = np.asarray(uv, float); fine = []
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(max(abs(b[0] - a[0]) / 2.5, abs(b[1] - a[1]) / .004)))
        for k in range(n): fine.append(a + (b - a) * k / n)
    fine.append(pts[-1]); fine = np.asarray(fine)
    out = []
    for r in t.line(fine):
        ln = LineString(r)
        if clip is not None: ln = ln.intersection(clip)
        for q in (getattr(ln, "geoms", None) or [ln]):
            if q.geom_type == "LineString" and q.length > 1.0: out.append(q)
    return out


def _taper_run(line, w0, spacing, soft=False):
    from core import pen
    pts, _ = pen.resample([tuple(c) for c in line.coords], spacing)
    if len(pts) < 2: return None
    n = len(pts); t = np.linspace(0, 1, n)
    prof = np.sin(np.pi * np.clip(t, 0, 1)) ** (.5 if soft else .75)
    return {"points": [list(map(float, p)) for p in pts], "widths": [float(x) for x in w0 * (.18 + .82 * prof)]}


def h_drapery(st, op, oid):
    import ops as OPS, ops_fig as OF
    gid = op.get("garment")
    base_item = _find(st, gid)
    if base_item is None or "garment" not in base_item: raise BadOp(f"drapery: no garment item '{gid}'", 'draw it first with {"op": "garment", "id": ..., "drape": true}')
    data = base_item["garment"]; name = data["figure"]; F = getattr(st, "figures", {}).get(name)
    if F is None or F.get("meta", {}).get("rig") is None: raise BadOp(f"drapery: garment '{gid}' needs figure '{name}'", "draw the figure first")
    st.dolls[name]                     # recorded read: drapery depends on the pose
    spec = data["spec"]
    if not spec.get("drape"): raise BadOp(f"drapery: garment '{gid}' was not built with \"drape\"", 'set "drape": true on the garment op')
    # rebuild the model exactly as the garment op did (the op is a pure function of the figure, the spec and the earlier layers)
    clouds = []
    for pid in spec.get("over") or []:
        it = _find(st, pid)
        if it is not None and (it.get("garment") or {}).get("cloud") is not None: clouds.append(it["garment"]["cloud"])
    gop = {k: v for k, v in spec.items() if k != "over"}
    gop["id"] = gid
    if op.get("style") or op.get("density") is not None:
        d = dict(gop.get("drape") if isinstance(gop.get("drape"), dict) else {})
        if op.get("style"): d["style"] = op["style"]
        if op.get("density") is not None: d["density"] = op["density"]
        gop["drape"] = d
    M = G.build(F, gop, _body_over(st, F), clouds)
    plan = M.drape; body = M.body; hu = body.hu; cl = plan.cl; style = plan.style
    fill = base_item.get("spec", {}).get("fill") or "cloth"
    L = OPS.ensure_layer(st, op.get("layer", _layer_of(st, gid)), "vector")
    base_hex = st.color(fill)
    shade = _resolve(st, fill, "shadow", _mix(base_hex, "#101020", .35)); deep = _resolve(st, fill, "deep", _mix(shade, "#0a0a18", .35)); line = _resolve(st, fill, "line", _mix(shade, "#0a0a18", .55))
    lining = _resolve(st, fill, "lining", shade); light_hex = _resolve(st, fill, "light", _mix(base_hex, "#ffffff", .42))
    W = st.weights["inner"] * .68 * float(op.get("line_weight", 1.0)) * float(style.get("line_mul", 1.0))
    tubes = sorted(M.tubes, key=lambda t: _order_key(M, t))
    # the current drawn regions: what is visible now, so an arm in front or a later tube clips the folds
    vis = {}
    for t in tubes:
        iid = gid if t.name == "torso" or ("torso" not in {q.name for q in M.tubes} and t is tubes[0]) else f"{gid}_{t.name}"
        it = _find(st, iid)
        if it is not None and it.get("geom") is not None: vis[t.name] = it["geom"]
    names = [t.name for t in tubes if t.name in vis]
    above = {}
    for k, nm in enumerate(names): above[nm] = unary_union([vis[n] for n in names[k + 1:]]) if k + 1 < len(names) else None
    L3 = FG._norm(np.array([st.light[0], -st.light[1], .55]))
    def shade_polys(nm):
        out = []
        for suffix in ("shade", "deep"):
            it = _find(st, f"{gid if nm == 'torso' or (names and nm == names[0] and 'torso' not in names) else f'{gid}_{nm}'}_{suffix}")
            if it is not None and it.get("geom") is not None: out.append(it["geom"])
        return unary_union(out) if out else None
    made = []
    hl_on = bool(op.get("highlight", style.get("highlight", True))) and cl["hl_alpha"] > 0
    shape_folds = {}
    for f in plan.active: shape_folds.setdefault(f["tube"], []).append(f)
    tube_map = {t.name: t for t in tubes}
    all_ridges = []
    for nm in names:
        t = tube_map[nm]; clip = vis[nm].buffer(-.2)
        if above.get(nm) is not None: clip = clip.difference(above[nm].buffer(.2))
        if clip.is_empty: continue
        shadows, shadows_deep, lights, reflected = [], [], [], []
        sh_region = shade_polys(nm)
        for f in shape_folds.get(nm, []):
            if f["rank"] == "small": continue
            torso_ = nm.startswith(("torso", "sleeve", "leg"))
            if f["family"] not in ("pipe", "pleat", "half_lock") and f["rank"] != "large" and not (torso_ and f["family"] in ("pull", "gather")): continue
            spine = np.asarray(f["spine"], float); w = float(f["width"])
            mid = spine[len(spine) // 2]
            # the sides of a ridge fold, read off the surface normal: the half that faces away from the light is the fold's shadow side
            eps = max(.04, w * .35)
            th_c, u_c = float(mid[0]), float(mid[1])
            rad = max(.05, float(np.linalg.norm(t.P[int(u_c * (t.n - 1)), :-1] - t.centres[int(u_c * (t.n - 1))], axis=1).mean())) * math.pi / 180.0
            dth = eps / rad
            pa, _, fa = t.map2(np.array([[th_c + dth, u_c]])); pb, _, fb = t.map2(np.array([[th_c - dth, u_c]]))
            if not (fa[0] or fb[0]): continue
            away = np.asarray(pa[0]) - np.asarray(pb[0])            # screen direction of the +theta side
            lt_screen = np.array([st.light[0], st.light[1]])
            plus_side_dark = float(away @ lt_screen) < 0
            plus_sign = 1 if plus_side_dark else -1                  # ribbon_uv's offset: +hu = +theta for a spine running in +u (u grows down the garment)
            # its dark side and crest (half-widths share the fold's width: large folds read as cylinders, small as lines)
            sign = 1 if f["sign"] > 0 else -1
            k_w = {"large": .46, "medium": .34}.get(f["rank"], .2)
            if f["family"] == "half_lock": k_w = .22
            elif f["family"] in ("pull", "gather"): k_w = .5
            wr = min(w * k_w, .14)                          # a very wide fold shades its side band, not its whole width (estimated cap .14 hu: above this a shape reads as a plate)
            off = sign * plus_sign * w * (.5 if f["family"] in ("pipe", "pleat") else .35)
            if _spine_len_hu(t, spine) < .5 and f["family"] in ("pipe", "pleat"):    # a pipe on a short drop is too stubby to shade: a fat ribbon there reads as an oval
                continue
            if f["family"] == "half_lock" and float(f["cause"].get("angle", 180)) < 120: continue    # at a sharp bend the rings overlap; the V is carried by its lines alone
            rib = DR.ribbon_uv(t, spine, wr, off, env=_ribbon_env(f))
            pg = _uv_poly(rib)
            if pg is not None:
                sc = t.poly(pg, t.front, smooth=hu * .004)
                if sc is not None: shadows.append(sc)
            if hl_on and f["family"] in ("pipe", "pleat", "half_lock"):
                hw = w * float(cl["hl_width"]) * (1.0 if f["rank"] == "large" else .7)
                rib2 = DR.ribbon_uv(t, spine, hw, -plus_sign * sign * w * .15, env=_ribbon_env(f))
                pg2 = _uv_poly(rib2)
                if pg2 is not None:
                    sc2 = t.poly(pg2, t.front, smooth=hu * .003)
                    if sc2 is not None: lights.append(sc2)
            if f["sign"] > 0: all_ridges.append((nm, f))
        emit_ = []
        if shadows:
            g = unary_union(shadows).buffer(0).intersection(clip)
            g = _poly(g)
            if g is not None and g.area > hu * hu * .002:
                al = float(cl["shadow_alpha"]) * float(op.get("shadow_alpha", 1.0))
                col = shade
                it = OF._shape_item(st, f"{gid}_drape_{nm}_shadow", g, None, {"figure": name, "garment": gid, "tube": nm, "owner": vis_item(M, gid, nm, tubes), "fill": fill})
                it["pieces"] = [(g, col, al)]
                it["color"] = col; OPS.put_item(st, L, it); made.append((it["id"], "shade"))
        if lights:
            g = unary_union(lights).buffer(0).intersection(clip)
            g = _poly(g)
            if g is not None and g.area > hu * hu * .002:
                pcs = []
                in_shade = g.intersection(sh_region) if sh_region is not None else None
                lit = g.difference(sh_region) if sh_region is not None else g
                crest = _mix(base_hex, light_hex, .75); refl = _mix(shade, base_hex, .7)
                alpha = float(cl["hl_alpha"]) * float(op.get("hl_alpha", 1.0))
                if lit is not None and not lit.is_empty: pcs.append((_poly(lit) or lit, crest, alpha))
                if in_shade is not None and not in_shade.is_empty and _poly(in_shade) is not None: pcs.append((_poly(in_shade), refl, min(.85, alpha + .15)))
                if pcs:
                    it = OF._shape_item(st, f"{gid}_drape_{nm}_light", g, None, {"figure": name, "garment": gid, "tube": nm, "owner": vis_item(M, gid, nm, tubes), "fill": fill})
                    it["pieces"] = pcs; it["color"] = crest; OPS.put_item(st, L, it); made.append((it["id"], "highlight"))
    # ---- fold lines by rank: large ones heaviest (fold Vs > pull lines: NOTES_costumes_weapons A1 [C] p34), small thinnest
    runs = []; spacing = max(.4, hu * .02); rank_len = {}
    for f in plan.active:
        nm = f["tube"]
        if nm not in vis: continue
        t = tube_map[nm]; clip = vis[nm].buffer(-.25)
        if above.get(nm) is not None: clip = clip.difference(above[nm].buffer(.2))
        if clip.is_empty: continue
        uv = f.get("valley") or f["spine"]
        k_w = DR.RANK_LINE[f["rank"]]
        if f["family"] == "half_lock": k_w = 1.15          # the heaviest wrinkle lines in the figure ([C] p34: strong fold wrinkles get a thicker line)
        elif f["family"] == "pull": k_w = min(k_w, .55)     # drawn thinner than the outline ([C] p34)
        for q in _visible_runs(t, uv, clip):
            w_line = W * k_w * (1.0 + (.5 * float(cl["sharp"]) if f["rank"] == "large" else 0.0)) * min(1.0, q.length / (hu * .55))     # a short line stays thin: a thick short stroke reads as a blot
            sp = _taper_run(q, w_line, spacing, soft=cl["sharp"] < .4)
            if sp: runs.append(sp); rank_len.setdefault(nm, {}).setdefault(f["rank"], []).append(q.length / hu)
            if cl.get("step") and f["rank"] != "small" and q.length > hu * .2:     # a thick cloth shows a step where the fold ends ([C] p31; TEMPLATES fold_v thickness step)
                e = np.asarray(q.coords[-1]); d = np.asarray(q.coords[-1]) - np.asarray(q.coords[max(0, len(q.coords) - 4)]); nrm = np.array([-d[1], d[0]]); nrm = nrm / (np.hypot(*nrm) or 1.0)
                tick = LineString([tuple(e), tuple(e + nrm * hu * .04), tuple(e + nrm * hu * .07 + d * .02)]).intersection(clip)
                if tick.geom_type == "LineString" and tick.length > 1:
                    sp2 = _taper_run(tick, W * k_w * .55, spacing)
                    if sp2: runs.append(sp2)
    if runs:
        sp = {"weight": None, "centreline": [{"points": r["points"], "widths": r["widths"]} for r in runs], "color": line, "figure": name, "garment": gid}
        it = OPS.gen_stroke(st, sp, L, f"{gid}_drape_lines"); OPS.put_item(st, L, it); made.append((it["id"], "fold_line"))
    # ---- hem thickness: a band of constant visible width along each hem edge, and a stitched hem line (thick cloth reads through its edge: TEMPLATES material table thick, [C] p31)
    thick = float(M.g["thickness"])
    hem_runs = []; bands = []; hem_widths = []
    W_hem = float(np.clip(thick * hu * 1.5 + .35, .55, 4.0)) * float(op.get("hem_thick", 1.0))
    hem_screen = {}
    for key, e in M.edges.items():
        t = tube_map.get(e["tube"])
        if t is None or t.name not in vis: continue
        uv = np.asarray(e["uv"])
        for r in t.line(uv):
            ln = LineString(r)
            if above.get(t.name) is not None: ln = ln.difference(above[t.name].buffer(.2))
            for q in (getattr(ln, "geoms", None) or [ln]):
                if q.geom_type != "LineString" or q.length < hu * .25: continue
                hem_screen.setdefault(t.name, []).append([tuple(map(float, c)) for c in q.coords])
                cc = np.asarray(q.coords)
                band = Polygon(np.r_[cc, (cc + np.array([0.0, W_hem]))[::-1]]).buffer(0)
                g_ = _poly(band)
                if g_ is not None: bands.append(g_)
                hem_widths.append(W_hem)
                hem_runs.append(_taper_run(q, W * .6, spacing, soft=True))
    if bands:
        gb = unary_union(bands).buffer(0)
        if not gb.is_empty:
            pieces = [(gb, deep if thick >= .03 else lining, .95)]
            it = OF._shape_item(st, f"{gid}_drape_hem", gb, None, {"figure": name, "garment": gid, "fill": fill})
            it["pieces"] = pieces; OPS.put_item(st, L, it); made.append((it["id"], "hem"))
    # a parallel stitch line for sewn cloth, just above the hem
    if float(cl["stiff"]) >= .25 and float(cl["thick"]) < .75:
        stitch = []
        for key, e in M.edges.items():
            t = tube_map.get(e["tube"])
            if t is None or t.name not in vis: continue
            uv = np.asarray(e["uv"], float).copy(); dulim = .1 / max(.8, plan.length(t)); uv[:, 1] -= dulim
            c0 = vis[t.name].buffer(-.25)
            if above.get(t.name) is not None: c0 = c0.difference(above[t.name].buffer(.2))
            for q in _visible_runs(t, uv, c0):
                sp2 = _taper_run(q, W * .32, spacing, soft=True)
                if sp2: stitch.append(sp2)
        if stitch:
            sp3 = {"weight": None, "centreline": [{"points": r["points"], "widths": r["widths"]} for r in stitch], "color": line, "figure": name, "garment": gid}
            it = OPS.gen_stroke(st, sp3, L, f"{gid}_drape_stitch"); OPS.put_item(st, L, it); made.append((it["id"], "stitch"))
    # ---- the plan: what the checks and material_pass read
    ridges = []
    for nm, f in all_ridges:
        t = tube_map[nm]
        for q in _visible_runs(t, f["spine"], vis[nm]):
            ridges.append([list(c) for c in q.coords])
    GL = OPS.ensure_layer(st, op.get("guide_layer", "drape_guides"), "guide")
    plan_data = _plan_data(M, plan, hem_screen, hem_widths, data, gid, name, vis, W, rank_len)
    OPS.put_item(st, GL, {"id": f"{gid}_drape_ridges", "kind": "guide", "spec": {"garment": gid, "note": "ridge lines for material_pass folds"}, "pieces": [], "centre": ridges, "geom": None, "drape": plan_data})
    st.op_info.update({"drapery": gid, "report": M.report.get("drape"), "items": [i for i, _ in made], "folds": len(plan.active), "large": sum(1 for f in plan.active if f["rank"] == "large"), "medium": sum(1 for f in plan.active if f["rank"] == "medium"), "small": sum(1 for f in plan.active if f["rank"] == "small")})


def vis_item(M, gid, nm, tubes):
    return gid if nm == "torso" or (tubes and nm == tubes[0].name and "torso" not in {q.name for q in tubes}) else f"{gid}_{nm}"


def _layer_of(st, gid):
    for L in st.layers:
        if any(it["id"] == gid for it in L.items): return L.name
    return "costume"


def _spine_len_hu(t, spine):
    sp = np.asarray(spine, float); deg, Y = DR._xy_metric(t); dg = np.interp(sp[:, 1], t.us, deg); ly = float(Y[-1]) or 1.0
    P = np.c_[sp[:, 0] * dg, sp[:, 1] * ly]
    return float(np.hypot(*np.diff(P, axis=0).T).sum())


def _ribbon_env(f):
    fam = f["family"]
    if fam == "pipe":
        return lambda t: (1 - np.clip((t - .85) / .15, 0, 1) * .4) * np.clip(t / .22, 0, 1) ** .7
    if fam == "half_lock":
        return lambda t: np.sin(np.clip(t, 0, 1) * math.pi) ** .5
    return lambda t: np.sin(np.clip(t, 0, 1) * math.pi) ** .7


def _plan_data(M, plan, hem_screen, hem_widths, data, gid, name, vis, W, rank_len):
    fold_data = [dict(f) for f in plan.folds]
    body = M.body
    joints = {j: body.j3[j].tolist() for j in ("el_l", "el_r", "kn_l", "kn_r", "sh_l", "sh_r", "wr_l", "wr_r", "hip_l", "hip_r", "pelvis", "neck") if j in body.j3}
    return {"garment": gid, "figure": name, "folds": fold_data, "active": [f["id"] for f in plan.active], "ranks": rank_len, "pose": data.get("pose"), "hems": {k: v for k, v in hem_screen.items()}, "hem_widths": list(hem_widths), "style": plan.sp["style"], "density": plan.style["density"],
            "cloth": plan.cl["name"], "seated": plan.seated, "bow": plan.sp.get("bow", 1.0), "pitch": float(body.rig["camera"]["pitch"]), "joints": joints, "report": M.report.get("drape"), "line_weight": W, "areas": {k: float(v.area) for k, v in vis.items()}}


HANDLERS = {"drapery": h_drapery}
