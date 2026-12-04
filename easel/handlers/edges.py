"""materials and edges: `material_pass` adds the marks of a surface's material; `edge_pass` designs its edges. See materials.py and the notes below.

Edge design. A surface's boundary is classified sample by sample into a role (contact, occlusion, turning, structural, hidden) and a light side; a rule table turns role, side and
contrast into a fill mode and an ink mode, independently (SPD-R05 boundaries are lost and found; SPD-R37 a sharp edge should not run far unbroken; SPD-R14/NOTES_inking_effects
contact edges carry the weight). Focal distance and depth move the mode a step sharper or softer. Fill modes feather the fill's own alpha, so anything behind it shows through;
ink modes rewrite line width and opacity. Everything is an ordinary item, replayed from the op, so moving the focal point or the light re-derives it through dependencies."""
import math, re, zlib
import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import LineString, Polygon, Point
from shapely.ops import unary_union
from core import BadOp, Layer, raw_items, pen
import light as LT
import materials as MT
import scene as SC

OP_DOC = r"""
MATERIALS AND EDGES (materials.py: skin hair fabric satin velvet sheer leather metal gold wood stone glass ceramic water)
 material_pass {"id": "mp", "source": FILL_LAYER | "root": ENTITY | "items": [ID] | "layers": [NAME], "treatment": "cel|soft|painterly|mixed", "lights": [GUIDE] (default all), "simplify": 0|1|2 (default by treatment),
               "tweaks": {ITEM_ID: {"opacity": k, "color": C, "hide": true}}: one generated mark's own numbers; `update` on a material item writes here and the pass re-runs
                "surfaces": {ITEM|ENTITY|FILL_NAME: {"material": NAME, "roughness": r, "form": "pillow|cylinder|bevel", "bevel": units, "plane": {"type": "floor", "y": Y, "z": Z},
                  "folds": [ITEM | [[x,y],...]], "fold_depth": 0.9, "fold_width": u, "flow": {"from": [x, y]} | {"angle": deg}, "strand_width": u, "reflects": [SURFACE] (null: automatic),
                  "real_size": world_units_across, "texture_scale": k, "texture_strength": k, "grain_angle": deg, "transmit": 0.8, "treatment": T, "stand_on": PLANE_SURFACE}},
                "layer": "materials", "specular": true, "env": true, "reflect": true, "texture": true, "transmit": true}
                Items {id}_{surface}_specular | _sheen | _env_dark | _env_light | _mirror_{caster} | _behind | _body_edge | _transmit | _tex_{kind}, roles specular, sheen, reflection, texture, transmission, translucency,
                each owned by its surface and clipped to it. Reads the same guides as light_pass, so {"op": "update", "target": "key", ...} moves them too; updating the pass's "surfaces" swaps a material without touching construction or light items.
 edge_pass     {"id": "ep", "source" | "root" | "items" | "layers" (as light_pass), "style": "clean|cel|soft|painterly|ink", "ink": [LAYER] (default every stroke layer), "focal": [x, y], "focal_r": u,
                "atmosphere": {"start": 0.3, "strength": 1.0} (depth from paint order; a surface "depth" overrides it), "surfaces": {ID: {"depth": 0..1}}, "fill": true, "lost_l": 7, "feather": units,
                "spans": [{"at": [x, y], "r": u, "fill": "hard|firm|soft|lost|broken", "ink": "hard|firm|soft|lost|broken", "why": "..."}], "budget": {"focal": 1.0, "subject": 0.6, "far": 0.25}, "force": false, "query": false}
                Classifies each surface's boundary (role: contact, occlusion, turning, structural; light or shadow side; contrast with what is beside it) and sets fill and ink edges independently.
                style clean/cel protects crispness: fills are never feathered and ink is never lost, only weight varies; spans that would soften need "force": true.
                `query` reports the classification without changing anything. The boundary is stored on each surface as `edge_map` for checks/edges.py.
"""

FILL_W = {"hard": 0.0, "firm": 0.0, "soft": 1.0, "lost": 2.4, "broken": 1.0}
INK_MODES = {"hard": (1.0, 1.25), "firm": (1.0, 1.0), "soft": (0.55, 0.78), "lost": (0.0, 0.35), "broken": (1.0, 1.0)}    # (opacity, width); broken also gets gaps. Hard's +25% is below the wedge weight of NOTES_inking_effects_horror (+40-60%) on purpose: outside a wedge shape it reads as a thicker outline. estimated
ORDER = ("lost", "soft", "firm", "hard")
LOST_L = 7.0                    # L* difference across an edge below which the shape is carried by value alone and the contour can go. speed.py edges(): lost dL < 6
FEATHER_FRAC = 0.035            # fill feather as a share of sqrt(surface area), clamped; "lost" is 2.4x this. estimated: small enough to keep the silhouette legible
SPILL = 0.22                    # how far past the boundary a soft fill edge reaches, as a share of its width: mostly inward, or it reads as a coloured glow. estimated
SPILL_DL = 18.0                 # L* across the edge above which a soft fill does not spill past the boundary. estimated
BROKEN_PERIOD = 26.0            # units between breaks along a "broken" run. estimated
TEXTURE_LEN = 0.16              # a line shorter than this share of sqrt(owner area) is texture, not structure. estimated
STRUCT_RE = re.compile(r"fold|seam|hem|crease|collar|contour|outline|rim_|edge|ridge", re.I)
TEX_RE = re.compile(r"hatch|strand|weave|grain|stipple|texture|tex_|fleck|pore", re.I)
RUN_SMOOTH = 5                  # samples: a class cannot change back and forth faster than this along the contour


# ===================================================================== material_pass
def h_material_pass(st, op, oid):
    import ops as OPS
    pid = op.get("id") or "mat"
    op = dict(op, id=pid)
    cfg, rig, surfaces, results = MT.run_pass(st, op)
    _drop_old(st, surfaces, pid)
    rid = SC.current_op(st)
    Lc = OPS._clip_layer(st, op, "materials", op["source"]) if op.get("source") else None
    made = []
    for s, items in results:
        if s.get("eid") is None:
            eid = f"surface.{s['id']}"
            if eid not in st.entities: SC.define(st, eid, {"kind": "object", "name": s["id"], "attrs": {"auto": "material"}}, rid)
            s["eid"] = eid; SC.add_link(st, eid, s["id"], "base", None, rid)
        if s["mat"] is not None and s["eid"] in st.entities:
            st.entities[s["eid"]]["material"] = s["matname"]
        L = Lc if Lc is not None else s["L"]
        at = None if Lc is not None else _after(st, L, s["id"])
        for k, rec in enumerate(items):
            iid = f"{pid}_{s['id']}_{rec['suffix']}"
            meta = dict(rec["meta"], **{"pass": pid, "role": rec["role"], "owner": s["id"], "material": s["matname"], "treatment": s["treat"], "surface_entity": s["eid"]})
            tw = (op.get("tweaks") or {}).get(iid) or {}
            if tw.get("hide"): continue
            if tw: rec = dict(rec, pieces=[(g, st.color(tw["color"]) if tw.get("color") else c, float(tw.get("opacity", o))) for g, c, o in rec["pieces"]])
            it = {"id": iid, "kind": "material", "spec": {"material_pass": pid, "role": rec["role"], "material": s["matname"]}, "pieces": rec["pieces"], "centre": None, "geom": None, "material": meta}
            st.__dict__.setdefault("_mat_stash", {})[iid] = (it, L, at, k)
            deps = [g["id"] for g in rig if "light" in rec["meta"] or rec["role"] in ("specular", "sheen", "reflection")]
            OPS.apply(st, {"op": "_mat_item", "key": iid, "entity": s["eid"], "role": rec["role"], "owner": s["id"], **({"depends": deps} if deps else {}), "cause": f"material_pass:{pid}"}, f"{oid}.{iid}")
            made.append(iid)
    st.op_info.update({"surfaces": [{"id": s["id"], "material": s["matname"], "treatment": s["treat"], "simplify": s.get("simp")} for s, _ in results], "items": made[:60], "items_n": len(made)})
    if not made: st.problem("MATERIAL_NOTHING_MADE", pid, "the pass made no items", "check materials are named on the surfaces and a key light reaches them", "WARN")


def _after(st, L, sid):
    """index after the last item in this layer owned by the surface: the material sits on top of its shading"""
    last = None
    rows = list(raw_items(L))
    for i, x in enumerate(rows):
        if x["id"] == sid: last = i
        elif any(l.get("owner") == sid for l in st.links.get(x["id"], [])): last = i
    return last


def h_mat_item(st, op, oid):
    it, L, after, nth = st._mat_stash.pop(op["key"])
    rows = list(raw_items(L))
    for i, x in enumerate(rows):
        if x["id"] == it["id"]: list.__setitem__(L.items, i, it); L.touch(); return
    at = len(rows) if after is None else min(after + 1 + nth, len(rows))
    list.insert(L.items, at, it); L.touch()


def _drop_old(st, surfaces, pid):
    """a material pass replaces this pass's items and any other material items on the same surfaces (a swap)"""
    owners = {s["id"] for s in surfaces}; n = 0
    for L in st.layers:
        keep = []; ch = False
        for it in raw_items(L):
            m = it.get("material") if isinstance(it.get("material"), dict) else None
            if m and (m.get("pass") == pid or m.get("owner") in owners): ch = True; n += 1; st.links.pop(it["id"], None); continue
            keep.append(it)
        if ch: L.items = keep; L.touch()
    return n


# ===================================================================== edge_pass: sampling the boundary
def _rings(G):
    out = []
    for p in pen._polys(G):
        out.append(np.asarray(p.exterior.coords, float))
        for r in p.interiors: out.append(np.asarray(r.coords, float))
    return out


def _resample(ring, step):
    ls = LineString(ring); n = max(8, int(ls.length / step)); out = np.array([ls.interpolate(i / n, normalized=True).coords[0] for i in range(n)])
    d = np.roll(out, -1, 0) - np.roll(out, 1, 0); t = d / (np.hypot(*d.T)[:, None] + 1e-9)
    return out, t, np.array([t[:, 1], -t[:, 0]]).T


def _in_mask(s, P_):
    g = s["grid"]; ij = np.array([(P_[:, 1] - g.y0) / g.cell - 0.5, (P_[:, 0] - g.x0) / g.cell - 0.5])
    return ndi.map_coordinates(s["mask"].astype(np.float32), ij, order=0, mode="constant") > 0.5


def _sample_L(L, P_, n, off, ppu):
    def rd(Q):
        yy = np.clip(np.round(Q[:, 1] * ppu).astype(int), 0, L.shape[0] - 1); xx = np.clip(np.round(Q[:, 0] * ppu).astype(int), 0, L.shape[1] - 1); return L[yy, xx]
    return np.median(np.stack([rd(P_ + n * o) for o in (off * 0.8, off, off * 1.4)], 0), axis=0)


def label_grid(st, surfaces, ppu):
    """the topmost surface index at each raster pixel (index in `surfaces`, -1 outside): which surface lies beside a boundary, in paint order"""
    from PIL import Image, ImageDraw
    k = float(ppu); im = Image.new("I", (int(st.w * k), int(st.h * k)), -1); dr = ImageDraw.Draw(im)
    for i in sorted(range(len(surfaces)), key=lambda j: surfaces[j]["z"]):
        for p in pen._polys(surfaces[i]["full"]):
            dr.polygon([(x * k, y * k) for x, y in p.exterior.coords], fill=i)
            for r in p.interiors: dr.polygon([(x * k, y * k) for x, y in r.coords], fill=-1)
    return np.asarray(im, np.int32)


# ===================================================================== classification
def classify(st, s, surfaces, labels, Lraster, rig, cfg):
    """one row per boundary sample: position, role, side, contrast"""
    step = max(1.2, 3.0 / st.ppu) if cfg["step"] is None else cfg["step"]
    pts, tan, nor, ringid, arc = [], [], [], [], []
    for r, ring in enumerate(_rings(s["full"])):
        if len(ring) < 4: continue
        P_, t, n = _resample(ring, step)
        inside_probe = _in_mask(s, P_ + n * 1.2)
        if inside_probe.mean() > 0.5: n = -n
        pts.append(P_); tan.append(t); nor.append(n); ringid.append(np.full(len(P_), r)); arc.append(np.arange(len(P_)) * step)
    if not pts: return None
    P_ = np.vstack(pts); n = np.vstack(nor); ring = np.concatenate(ringid); arcs = np.concatenate(arc)
    # ----- what is beside each sample: the label a little outside
    ppu = cfg["label_ppu"]
    tol = max(1.5, cfg["contact_tol"])
    def lab(Q):
        yy = np.clip(np.round(Q[:, 1] * ppu).astype(int), 0, labels.shape[0] - 1); xx = np.clip(np.round(Q[:, 0] * ppu).astype(int), 0, labels.shape[1] - 1); return labels[yy, xx]
    outl = lab(P_ + n * tol); my = next(i for i, c in enumerate(surfaces) if c is s)
    role = []
    for j, li in enumerate(outl):
        if li == my: role.append("hidden"); continue
        if li < 0:
            role.append("structural" if (s.get("plane") or s.get("form") == "bevel") else "turning"); continue
        c = surfaces[li]
        if c["z"] > s["z"] + 1e-6: role.append("hidden"); continue          # c lies over s here: s's edge is under it
        touching = s.get("stand_on") == c["id"] or (s.get("eid") and c.get("eid") and (s["eid"], c["eid"]) in cfg["rels"]) or abs(s["z"] - c["z"]) <= 1.5 * cfg["depth_step"]
        role.append("contact" if touching else "occlusion")
    # ----- light side
    keys = [g for g in rig if g["role"] in LT.KEYLIKE and g["type"] != "environment"]
    if keys:
        E = LT.irradiance(keys[0], s, 0.0); g = s["grid"]; Qi = P_ - n * 1.0
        ij = np.array([(Qi[:, 1] - g.y0) / g.cell - 0.5, (Qi[:, 0] - g.x0) / g.cell - 0.5]); nl = ndi.map_coordinates(np.asarray(E, np.float32), ij, order=1, mode="nearest")
        side = np.where(nl >= cfg["terminator"], "lit", "shadow")
    else: side = np.array(["lit"] * len(P_))
    # ----- contrast with what is beside it, read off the picture (ink lines are skipped by a median of three offsets)
    d = max(2.0, cfg["contact_tol"] + 0.6)
    Lin = _sample_L(Lraster, P_, -n, d, st.ppu); Lout = _sample_L(Lraster, P_, n, d, st.ppu); dL = np.abs(Lin - Lout)
    return {"P": P_, "n": n, "role": np.array(role), "side": np.asarray(side), "dL": dL, "ring": ring, "arc": arcs}


def _step_mode(m, k):
    if m == "broken": return m
    return ORDER[int(np.clip(ORDER.index(m) + k, 0, 3))]


def rule(role, side, dL, cfg, material):
    """-> (fill, ink, why). The table in one place. Hard-edged materials keep their turning edges, soft ones lose them sooner"""
    lost = dL < cfg["lost_l"]
    hint = (MT.MATERIALS.get(material) or {}).get("edge", "firm")
    if role == "hidden": return None, None, "hidden"
    if role == "contact": return "firm", "hard", "contact"                                        # the seam carries the weight
    if role == "occlusion": return "firm", ("firm" if not lost else "soft"), "occlusion"
    if role == "structural": return "hard", ("firm" if hint == "soft" else "hard"), "structural"
    # a turning edge
    if side == "lit": fill = "firm" if not lost else "soft"; ink = "firm" if not lost else "soft"
    else: fill = "soft" if not lost else "lost"; ink = "firm" if not lost else "lost"
    if hint == "hard": fill = "firm" if fill in ("soft", "lost") else fill                        # metal and glass turn sharply (artdirection metal_polished edge hard)
    if hint == "soft" and fill == "firm": fill = "soft"                                          # skin, satin, velvet (artdirection: soft inside)
    if hint == "broken" and not lost: fill = "broken"; ink = "broken"
    return fill, ink, "turning_" + side


def apply_depth_focal(m, dist, r, depth, cfg):
    """depth moves a mode softer, the focal point sharper. Neither ever invents a lost edge on a clean style (that is the caller's job)"""
    k = 0
    if cfg["focal"] is not None:
        if dist < r: k += 1
        elif dist > 2.2 * r: k -= 1
    if depth > 0.55: k -= 1
    if depth > 0.82: k -= 1
    return _step_mode(m, k)


# ===================================================================== fill feather
def feather_alpha(st, s, em, cfg):
    """-> (alpha field on a padded grid, grid, outer polygon, half-widths) or None when nothing softens. The alpha ramps across a soft span's width, centred on the boundary; everywhere else it is exactly 1 so the original polygon edge stays exact"""
    feather = cfg["feather_fix"] if cfg["feather_fix"] is not None else float(np.clip(FEATHER_FRAC * math.sqrt(s["full"].area), 1.2, 9.0))
    widths = np.array([FILL_W.get(m, 0.0) for m in em["fill"]], float) * feather * (1 + 1.2 * em["depth"])
    if not em.get("force_fill"):           # an intact ink line keeps the fill's edge under it: feather only where the line has gone soft or lost, or the fill spills past the line as a halo
        widths[~np.isin(em["ink"], ("soft", "lost"))] = 0.0
        if "dL" in em: widths[np.asarray(em["dL"]) >= SPILL_DL] = 0.0    # against strong contrast a soft fill fades to paper: keep the shape, soften only the line
    if widths.max() < 0.2: return None
    # broken spans alternate wide and tight along the run
    broken = em["fill"] == "broken"
    if broken.any():
        phase = np.mod(em["arc"], BROKEN_PERIOD) / BROKEN_PERIOD
        widths[broken] = widths[broken] * np.where(phase[broken] < 0.5, 0.0, 1.0)
    B = s["full"].bounds; pad = float(widths.max()) * 1.5 + 2
    cell = max(0.6, 1.0 / st.ppu)
    g = LT.Grid((B[0] - pad, B[1] - pad, B[2] + pad, B[3] + pad), cell)
    M = g.raster(s["full"]) > 0.5; X, Y = g.xy()
    d = ndi.distance_transform_edt(M) * cell - ndi.distance_transform_edt(~M) * cell
    seed = np.ones_like(M, bool); ii = np.clip(np.round([(em["P"][:, 1] - g.y0) / cell - 0.5, (em["P"][:, 0] - g.x0) / cell - 0.5]).astype(int), 0, [[g.H - 1], [g.W - 1]]); seed[ii[0], ii[1]] = False
    _, nn = ndi.distance_transform_edt(seed, return_indices=True)
    lookup = np.full(g.H * g.W, -1, dtype=int); lookup[ii[0] * g.W + ii[1]] = np.arange(len(em["P"]))
    idx = lookup[nn[0] * g.W + nn[1]]; W = widths[idx]
    W = ndi.gaussian_filter(W, 2.0)
    Sp = ndi.gaussian_filter(np.where(em.get("dL", np.zeros(len(em["P"])))[idx] < SPILL_DL, SPILL, 0.0), 2.0) if "dL" in em else SPILL   # a soft edge against a strong contrast fades inward only, or it smears onto the paper
    ramp = np.clip((d + W * Sp) / np.maximum(W, 1e-3), 0, 1)
    b = pen.smoothstep(0.15, 0.6, W)
    alpha = np.where((d > W * (1 - Sp) + 0.5) | (d < -W * Sp - 0.5), (d > 0).astype(float), ramp)        # past the ramp: solid inside, nothing outside
    alpha = np.where(W <= 0.15, 1.0, alpha * b + (1 - b))
    outer = _outer_band(s, em, widths, g, W * (Sp / SPILL if np.ndim(Sp) else 1.0), d)
    return alpha.astype(np.float32), g, outer, W


def _outer_band(s, em, widths, g, W, d):
    """the part of the picture the soft edge may spill into: only around softened spans"""
    from skimage.measure import find_contours
    field = np.where((d < 0) & (d > -W * SPILL - 0.2) & (W > 0.2), 1.0, 0.0).astype(np.float32)
    if field.max() < 0.5: return Polygon()
    band = LT.iso_geom(ndi.gaussian_filter(field, 0.6), 0.5, g, 0.15)
    return band.buffer(0.2)


def feather_pieces(geom, color, opacity, alpha, g, W, levels, outer=None):
    """a polygon drawn through an alpha field as nested contours: the same ladder as light.field_pieces, so the stack reaches exactly `opacity` where alpha = 1"""
    pieces = []; prev = 0.0
    clip = geom if outer is None or outer.is_empty else unary_union([geom, outer])
    for k in range(levels):
        lev = (k + 0.5) / levels
        A = (k + 1) / levels * opacity
        a = 1 - (1 - A) / max(1 - prev, 1e-6); prev = A
        c = LT.iso_geom(alpha, lev, g, 0.08)
        if c.is_empty: continue
        c = LT.clip_to(c, clip)
        if not c.is_empty and c.area > 0.02: pieces.append((c, color, round(float(a), 5)))
    return pieces


def apply_fill(st, s, em, cfg, st_col=None):
    """feather the fill of one surface and of everything it owns (vector mode), through the same alpha"""
    fa = feather_alpha(st, s, em, cfg)
    if fa is None: return 0
    alpha, g, outer, W = fa
    levels = int(np.clip(float(W.max()) * st.ppu / 1.2, 4, 14))
    it = s["it"]
    if not it.get("pieces"): return 0
    new = []
    for i, (geom, color, op) in enumerate(it["pieces"]):
        if i == 0 and not geom.is_empty:
            new += feather_pieces(geom, color, op, alpha, g, W, levels, outer)
        else: new.append((geom, color, op))
    it["pieces"] = new
    s["L"].touch()
    owned = 0
    band = LT.iso_geom(np.clip(W, 0, 1).astype(np.float32), 0.4, g, 0.2).buffer(0.5)     # where the feather is alive: a mark that does not touch it keeps its pieces
    if s["L"].kind == "vector" and not band.is_empty:
        for L in st.layers:
            if L is not s["L"]: continue
            for x in raw_items(L):
                if any(l.get("owner") == s["id"] for l in st.links.get(x["id"], [])) and x.get("pieces"):
                    ps = []
                    for gm, c, o in x["pieces"]:
                        if gm.is_empty: continue
                        if not gm.intersects(band): ps.append((gm, c, o)); continue         # interior marks are not touched: re-laddering them would stack hundreds of faint layers
                        ps += feather_pieces(gm, c, o, alpha, g, W, min(levels, 4))
                    x["pieces"] = ps; owned += 1; L.touch()
    return owned + 1


# ===================================================================== ink
def line_kind(it, cl_len, area):
    spec = it.get("spec") or {}
    if spec.get("texture") or TEX_RE.search(it["id"]): return "texture"
    if STRUCT_RE.search(it["id"]) or spec.get("anatomy"): return "structural"
    return "structural" if cl_len >= TEXTURE_LEN * math.sqrt(max(area, 1.0)) else "texture"


def apply_ink(st, surfaces, ems, cfg, budget):
    """rewrite the width and opacity of every stroke item, per point: a line on a classified boundary takes that boundary's ink mode; an interior line takes focal and depth only"""
    import ops as OPS
    from scipy.spatial import cKDTree
    all_pts = []; modes = []
    for s, em in ems:
        keep = em["ink"] != None    # hidden samples have no ink   # noqa: E711
        all_pts.append(em["P"][keep]); modes.append(em["ink"][keep])
    if not all_pts: return {"lines": 0, "structural": 0, "texture": 0, "omitted_spans": 0}
    tree = cKDTree(np.vstack(all_pts)); mode_arr = np.concatenate(modes)
    surf_geo = [(s["id"], s["full"], s.get("depth_value", 0.0)) for s, _ in ems]
    stats = {"lines": 0, "structural": 0, "texture": 0, "omitted_spans": 0}
    ink_layers = cfg["ink"]
    tex_ptrs = []
    for L in st.layers:
        if L.kind != "vector" or L.draft or L.name in cfg["no_ink"]: continue
        if ink_layers is not None and L.name not in ink_layers: continue
        for it in list(raw_items(L)):
            if it.get("kind") != "stroke" or not it.get("centre"): continue
            cls = OPS.item_centrelines(it); out = []; ch = False
            for c in cls:
                P_ = np.asarray(c["points"], float); n = len(P_)
                if n < 2: out.append(c); continue
                length = float(np.hypot(*np.diff(P_, axis=0).T).sum())
                mid = P_[n // 2]; area = 1.0
                for sid, g, _ in surf_geo:
                    if g.bounds[0] <= mid[0] <= g.bounds[2] and g.bounds[1] <= mid[1] <= g.bounds[3] and g.contains(Point(float(mid[0]), float(mid[1]))): area = g.area; break
                kind = line_kind(it, length, area); stats[kind] += 1; stats["lines"] += 1
                W = np.asarray(c["widths"], float); opa = np.asarray(c.get("opacity") or [1.0] * n, float)
                hw = float(np.median(W)) * 0.5
                dist, ix = tree.query(P_, distance_upper_bound=max(cfg["contact_tol"] * 2.0, hw + 1.5))
                on = np.isfinite(dist)
                fo = np.ones(n); fw = np.ones(n)
                modes_here = np.array(["firm"] * n, dtype=object)
                if on.any():
                    mm = mode_arr[np.where(on, ix, 0)]; modes_here = np.where(on, mm, modes_here)
                if not on.any() or kind == "texture":
                    # interior line: focal and depth set it; texture fades faster
                    depth = 0.0
                    for sid, g, dv in surf_geo:
                        if g.bounds[0] <= mid[0] <= g.bounds[2] and g.bounds[1] <= mid[1] <= g.bounds[3]: depth = dv; break
                    m = "firm"; d = float(np.hypot(*(mid - cfg["focal"]))) if cfg["focal"] is not None else 0.0
                    if not cfg["protect"]: m = apply_depth_focal(m, d, cfg["focal_r"], depth, cfg)
                    if kind == "texture" and not cfg["protect"]: m = _step_mode(m, -1) if cfg["focal"] is None or d > cfg["focal_r"] else m
                    modes_here = np.array([m] * n, dtype=object)
                    if kind == "texture": tex_ptrs.append((L, it, c, np.mean(P_, 0), length))
                for m in ("hard", "soft", "lost", "broken"):
                    w_ = modes_here == m
                    if not w_.any(): continue
                    o_, wd_ = INK_MODES[m]
                    fo[w_] = o_; fw[w_] = wd_
                    if m == "broken":
                        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P_, axis=0).T))]); ph = np.mod(arc, BROKEN_PERIOD) / BROKEN_PERIOD
                        fo = np.where(w_ & (ph > 0.62), 0.0, fo)
                if cfg["protect"]:
                    fo = np.maximum(fo, 0.88); fw = np.clip(fw, 0.75, 1.3)
                fo = ndi.gaussian_filter1d(fo, 1.2, mode="nearest"); fw = ndi.gaussian_filter1d(fw, 1.2, mode="nearest")
                stats["omitted_spans"] += int((fo < 0.1).sum() > 0)
                if np.abs(fo - 1).max() > 1e-3 or np.abs(fw - 1).max() > 1e-3: ch = True
                out.append(dict(c, widths=(W * fw).tolist(), opacity=(opa * fo).tolist()))
            if ch: OPS.put_centrelines(st, L, it, out)
    return stats, tex_ptrs


def enforce_budget(st, tex_marks, mat_marks, surfaces, ems, cfg, budget):
    """keep the marks a zone is allowed, nearest the focal point first. A mark over budget is removed (texture ink) or dropped from its pieces (material texture)"""
    if not budget: return {}
    F = cfg["focal"]; r = cfg["focal_r"]
    def zone(p, depth):
        if depth >= 0.55: return "far"
        if F is not None and float(np.hypot(*(np.asarray(p) - F))) < r: return "focal"
        return "subject"
    groups = {}
    for L, it, c, p, ln in tex_marks: groups.setdefault(zone(p, 0.0), []).append(("ink", L, it, c, p))
    for s, items in mat_marks:
        depth = s.get("depth_value", 0.0)
        for it, L in items:
            for pc in list(it["pieces"]):
                groups.setdefault(zone(pc[0].centroid.coords[0], depth), []).append(("mat", L, it, pc, pc[0].centroid.coords[0]))
    report = {}
    for z, marks in groups.items():
        keep_f = float(budget.get(z, 1.0))
        if F is not None: marks.sort(key=lambda m: float(np.hypot(*(np.asarray(m[4]) - F))))
        keep = int(round(len(marks) * keep_f)); dropped = 0
        for m in marks[keep:]:
            if m[0] == "mat":
                it = m[2]
                it["pieces"] = [x for x in it["pieces"] if x is not m[3]]; m[1].touch(); dropped += 1
            else:
                m[3]["opacity"] = [0.0] * len(m[3]["points"]); dropped += 1
        report[z] = {"kept": len(marks) - dropped, "before": len(marks)}
    return report


# ===================================================================== edge_pass
def h_edge_pass(st, op, oid):
    import ops as OPS, render as R, look as LK
    pid = op.get("id") or "edges"; op = dict(op, id=pid)
    style = op.get("style", "soft")
    if style not in ("clean", "cel", "soft", "painterly", "ink", "auto"): raise BadOp(f"edge_pass: unknown style '{style}'", "one of clean, cel, soft, painterly, ink")
    protect = style in ("clean", "cel")
    cfg0 = LT.config(st, {k: v for k, v in op.items() if k in ("depth_step", "treatment", "terminator")})
    cfg0.update({"protect": protect, "style": style, "focal": np.asarray(op["focal"], float) if op.get("focal") else None, "focal_r": float(op.get("focal_r", 0.22 * min(st.w, st.h))),
                 "lost_l": float(op.get("lost_l", LOST_L)), "feather_fix": op.get("feather"), "step": op.get("step"),
                 "label_ppu": float(st.ppu), "contact_tol": float(op.get("contact_tol", 2.0)), "ink": op.get("ink"), "no_ink": set(op.get("no_ink") or ()),
                 "rels": {(r["a"], r["b"]) for r in st.relations if r["rel"] in SC.ATTACHMENT_RELS} | {(r["b"], r["a"]) for r in st.relations if r["rel"] in SC.ATTACHMENT_RELS}})
    surfaces = LT.collect(st, op, cfg0)
    if not surfaces: raise BadOp("edge_pass found no surface", "check source/root/items/layers, or lower min_area")
    if op.get("items"): MT.paint_order_z(st, surfaces, cfg0)
    over = op.get("surfaces") or {}
    atmos = op.get("atmosphere")
    zs = [s["z"] for s in surfaces]; zr = max(zs) - min(zs)
    for s in surfaces:
        LT.build_fields(st, s, cfg0)
        o = {**over.get(s.get("eid") or "", {}), **over.get(s["it"].get("name") or "", {}), **over.get(s["id"], {})}
        depth = o.get("depth")
        if depth is None and atmos:     # depth from paint order, nothing softens before `start`
            start = float(atmos.get("start", 0.3)); depth = max(0.0, (1 - (s["z"] - min(zs)) / zr - start) / max(1 - start, 1e-3)) * float(atmos.get("strength", 1.0)) if zr > 1e-6 else 0.0
        elif depth is None: depth = 0.0
        s["depth_value"] = float(np.clip(depth, 0, 1))
        s["material"] = o.get("material") or s.get("material") or (MT.resolve(SC.material_of(st, s["eid"]))[0] if s.get("eid") and s["eid"] in st.entities else None)
    labels = label_grid(st, surfaces, cfg0["label_ppu"])
    pm = R.composite(st, None); rgb = pm[..., :3] + (1 - pm[..., 3:4]) * np.ones(3)
    Lr = np.asarray(LK.lstar(rgb), np.float32)
    rig = LT.rig_of(st, op.get("lights"))
    ems = []
    for s in surfaces:
        if s.get("eid") and s["eid"] in st.entities and SC.is_protected(st, s["eid"])[0]:
            st.problem("EDGE_PROTECTED_SKIP", s["id"], f"'{s['id']}' belongs to a protected entity; its edges were left alone", "lift the protection, or exclude it from the pass", "WARN"); continue
        c = classify(st, s, surfaces, labels, Lr, rig, cfg0)
        if c is None: continue
        ems.append((s, c))
    for s, c in ems: decide(s, c, surfaces, cfg0, op)
    total_fill = sum(int((c["fill"] != "hard").sum()) for _, c in ems)
    stats = {"surfaces": [summary(s, c) for s, c in ems], "style": style, "protected": protect}
    if op.get("query"):
        st.op_info.update(stats); st.op_info["query"] = True
        return
    # fill edges (the crisp styles keep every fill edge exact)
    fills = 0
    if op.get("fill", True) and not protect:
        for s, c in ems: fills += apply_fill(st, s, c, cfg0)
    stored = {}
    for s, c in ems:
        s["it"]["edge_map"] = store(c, s, op, style); stored[s["id"]] = len(c["P"])
    ink_stats = {"lines": 0, "structural": 0, "texture": 0, "omitted_spans": 0}; tex_marks = []; mat_marks = []
    if op.get("ink", True) is not False:
        r_ = apply_ink(st, surfaces, ems, cfg0, op.get("budget"))
        if isinstance(r_, tuple): ink_stats, tex_marks = r_
        else: ink_stats = r_
    if op.get("budget"):
        for s, c in ems:
            own = [(it, L) for L in st.layers for it in raw_items(L) if isinstance(it.get("material"), dict) and it["material"].get("owner") == s["id"] and it["material"].get("role") == "texture"]
            mat_marks.append((s, own))
        rep = enforce_budget(st, tex_marks, mat_marks, surfaces, ems, cfg0, op["budget"])
        st.op_info["budget"] = rep
    # spans the caller forced: applied last, over the rules (an explicit span is a design decision, reported as such)
    forced = apply_spans(st, op, ems, surfaces, cfg0, protect)
    st.scene_state.setdefault("edge_design", {})[pid] = {"style": style, "protect": protect, "surfaces": list(stored), "focal": list(map(float, cfg0["focal"])) if cfg0["focal"] is not None else None, "focal_r": cfg0["focal_r"], "lost_l": cfg0["lost_l"]}
    st.op_info.update(stats); st.op_info.update({"ink": ink_stats, "feathered": fills, "forced_spans": forced, "fill_samples_softened": total_fill})


def decide(s, c, surfaces, cfg, op):
    fill, ink, why = [], [], []
    for i in range(len(c["P"])):
        f, k, y = rule(c["role"][i], c["side"][i], float(c["dL"][i]), cfg, s.get("material"))
        fill.append(f); ink.append(k); why.append(y)
    fill = np.array(fill, dtype=object); ink = np.array(ink, dtype=object); why = np.array(why, dtype=object)
    if RUN_SMOOTH > 1:
        for arr in (fill, ink):
            for r in np.unique(c["ring"]):
                w_ = c["ring"] == r
                arr[w_] = _smooth_runs(arr[w_], RUN_SMOOTH)
    # focal and depth move each span a step, except a clean style (it may only tighten)
    fd = s.get("depth_value", 0.0); F = cfg["focal"]; R_ = cfg["focal_r"]
    dist = np.full(len(c["P"]), 0.0) if F is None else np.hypot(*(c["P"] - F).T)
    for i in range(len(c["P"])):
        if fill[i] is None: continue
        if cfg["protect"]:
            fill[i] = "hard"
            if ink[i] in ("lost", "soft", "broken"): ink[i] = "firm"
            continue
        if fill[i] != "broken": fill[i] = apply_depth_focal(fill[i], float(dist[i]), R_, fd, cfg)
        if ink[i] != "broken": ink[i] = apply_depth_focal(ink[i], float(dist[i]), R_, fd, cfg)
        # a shadow side beside a low contrast edge can lose its ink only there; near the focal point it stays
        if ink[i] == "lost" and F is not None and dist[i] < R_: ink[i] = "soft"
    c.update(fill=fill, ink=ink, why=why, depth=np.full(len(c["P"]), fd))


def _smooth_runs(arr, k):
    """a run shorter than k samples takes its neighbours' mode, so a contour is not stippled by the classifier"""
    arr = arr.copy(); n = len(arr); i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[j + 1] == arr[i]: j += 1
        if (j - i + 1) < k and n > (j - i + 1):
            l = arr[i - 1] if i > 0 else arr[j + 1 if j + 1 < n else 0]
            r = arr[(j + 1) % n]
            pick = l if l is not None else r
            if pick is not None and arr[i] is not None:
                arr[i:j + 1] = pick
        i = j + 1
    return arr


def summary(s, c):
    def share(a, keys):
        v = [x for x in a if x is not None]; n = max(1, len(v))
        return {k: round(sum(1 for x in v if x == k) / n, 3) for k in keys if any(x == k for x in v)}
    return {"id": s["id"], "material": s.get("material"), "roles": {k: int((c["role"] == k).sum()) for k in np.unique(c["role"])}, "fill": share(c["fill"], FILL_W), "ink": share(c["ink"], INK_MODES), "depth": s.get("depth_value", 0.0)}


def store(c, s, op, style):
    keep = c["fill"] != None   # noqa: E711
    return {"pass": op["id"], "style": style, "P": np.round(c["P"][keep], 2).tolist(), "fill": c["fill"][keep].tolist(), "ink": c["ink"][keep].tolist(),
            "why": c["why"][keep].tolist(), "role": c["role"][keep].tolist(), "dL": np.round(c["dL"][keep], 1).tolist(), "depth": s.get("depth_value", 0.0)}


def apply_spans(st, op, ems, surfaces, cfg, protect):
    """explicit `spans`: a circle on the picture sets fill and ink modes for what is inside it (local sharpen or soften)"""
    import ops as OPS
    out = []
    for sp in op.get("spans") or ():
        at = np.asarray(sp["at"], float); r = float(sp.get("r", 12.0))
        fm = sp.get("fill"); im = sp.get("ink")
        if protect and not op.get("force") and (fm in ("soft", "lost", "broken") or im in ("soft", "lost", "broken")):
            st.problem("EDGE_CRISP_PROTECTED", f"at {list(at)}", f"style '{cfg['style']}' protects this edge; the span was not applied", "send \"force\": true if the softening is intentional", "INFO"); continue
        for s, c in ems:
            w_ = np.hypot(*(c["P"] - at).T) < r
            if not w_.any(): continue
            if fm is not None:
                c2 = {"fill": np.where(w_ & (c["fill"] != None), fm, c["fill"]), "arc": c["arc"], "P": c["P"], "depth": c["depth"], "ink": c["ink"], "force_fill": True, "dL": c["dL"]}   # noqa: E711
                if fm in ("soft", "lost", "broken"):
                    apply_fill(st, s, c2, cfg)
                else: pass
                s["it"]["edge_map"]["fill"] = [fm if ww else x for x, ww in zip(s["it"]["edge_map"]["fill"], w_[c["fill"] != None])]   # noqa: E711
            if im is not None:
                for L in st.layers:
                    if L.kind != "vector" or (cfg["ink"] is not None and L.name not in cfg["ink"]): continue
                    for it in list(raw_items(L)):
                        if it.get("kind") != "stroke" or not it.get("centre"): continue
                        cls = OPS.item_centrelines(it); ch = False; outl = []
                        for cc in cls:
                            P_ = np.asarray(cc["points"], float); opa = np.asarray(cc.get("opacity") or [1.0] * len(P_), float); W = np.asarray(cc["widths"], float)
                            n_ = np.hypot(*(P_ - at).T) < r
                            if not n_.any(): outl.append(cc); continue
                            o_, wd_ = INK_MODES[im]; ch = True
                            win = ndi.gaussian_filter1d(n_.astype(float), 1.5, mode="nearest")
                            outl.append(dict(cc, opacity=(opa * (1 - win) + opa * o_ * win).tolist(), widths=(W * (1 - win) + W * wd_ * win).tolist()))
                        if ch: OPS.put_centrelines(st, L, it, outl)
        out.append({"at": at.tolist(), "r": r, "fill": fm, "ink": im, "why": sp.get("why", "")})
    return out


HANDLERS = {"material_pass": h_material_pass, "_mat_item": h_mat_item, "edge_pass": h_edge_pass}
