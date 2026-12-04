"""spatial ops (phase 28): a camera object and solids built in world metres through it. Everything visible is an ordinary item
in a vector layer; the camera is a tracked ruler, so `easel.py update DOC OP '{"yaw": 20}'` reprojects every dependent without manual ops.

Provenance of numbers: see templates/scene.json `camera3d` (Fowler via DATA/layout) and perspective.py.
"""
import math
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from core import BadOp, raw_items
import scene as SC
import perspective as PS
import construct2 as C2

OP_DOC = r"""
SPATIAL (world metres: X right, Y up, Z away; one camera, every solid reprojects when it changes; `easel.py update DOC CAMERA_OP '{...}'` is the camera move)
 camera3d       {"name": "cam", "preset": "normal|low|high|eye_legacy", "height": 1.6, "eye": [x,y,z], "yaw": 0, "pitch": 0 (degrees, + looks up, - looks down), "roll": 0, "fov": 50,
                 "projection": "rectilinear|curvilinear|fisheye|orthographic", "horizon_frac": 0.59, "shift": [dx, dy]}
                preset normal = Fowler's horizon 0.59 (DATA/layout); old easel default 0.40 is preset eye_legacy. Registers ruler `name` (kind perspective), so strokes can "snap" to it.
                1-point: yaw 0 pitch 0. 2-point: yaw != 0. 3-point: pitch != 0.
 persp_guides   {"camera": "cam", "layer": "persp_guides", "horizon": true, "vp_lines": 16, "grid": {"y": 0, "spacing": 1, "extent": 20}}   reprojected guides (`look --guides`); curved in curved projections
 solid3d        {"camera", "name", "prim": "box|cylinder|disc|arch|stairs|ramp|lathe|prism|plane", size keys (w,h,d,r,r2,thickness,rise,run,n,profile,hollow,depth), "at": [x,y,z], "rot": yaw_deg,
                 "tilt": [x_deg, z_deg], "material": "wood|stone|...", "colors": {material: "#hex"|palette name}, "pattern": {...}, "patterns": {face: {...}}, "wear": 0-1, "on": "table.top", "at_on": [dx,dz], "float": false, "lod": "auto|0|1|2", "weight", "layer": "scene3d"}
 repeat3d       solid3d keys + {"count": 6, "step": [dx,dy,dz]}: equal real spacing, converging by itself; or prop keys with "type"
 prop3d         {"camera", "name", "type": "table|chair|stool|chest|cabinet|bookshelf|mug|vase|lantern|hammer|sword|axe|cart|car" | "component": NAME, dims override template, "open": deg (chest) or [m,...] (cabinet drawers),
                 "at", "rot", "on", "at_on", "wear", "lod", "colors", "parts": {PART_ID: {"offset": [x,y,z], "rot": deg, "material": "...", "pattern": {...}, "hide": true}}, "hold": {"part": ID, "t": 0.5, "L_m": 0.18, "side": 1, "skin": "#hex"}}
 room3d         {"camera", "name", "w","d","h","thick","walls": {"back|left|right|front": {"openings": [{"kind": "door|window|arch", "x", "w", "h", "sill", "open", "hinge", "shape": "rect|arch", "shutters": n}]}}, "floor": PATTERN, "wall_pattern", "ceiling": true, "beams": [z...], "stairs": {"at": [x,z], "n", "w", "rise", "run", "rot"}}
 building3d     {"camera", "name", "w","d","h", "bays": {"n": 5, "door": 2, "upper": 3.4, "shutters": 1}, "front": {"openings": [...]}, "roof": {"pitch": 40, "overhang": 0.4, "pattern": ...}, "chimney": {...}, "steps": {...}, "wall_pattern", "at", "rot"}
 component3d    {"name", "parts": [{"id": "leg", "prim": "box", ...}, ...]}  a reusable definition; "prop3d" with "component" instances it and "parts" edits one instance only
 persp_lines    {"camera", "name", "groups": {"a": {"axis": "z|x|free", "incline": false, "segments": [[[x,y],[x,y]],...] | "items": [id...]}}}  declares hand-drawn lines for the convergence check
 persp_place    {"camera", "name", "at": [x,y,z], "height_m": 1.7}  world placement for a figure: anchors place.NAME.foot/head; a figure with the same name is checked against it
 PATTERN: {"kind": "planks|tiles|checker|bricks|shingles|courses", "spacing": m, "height": m, "width": m, "axis": "u|v", "alt": material, "weight", "opacity", "min_gap"} laid on the face in metres.
"""

LAYER_DEFAULT = "scene3d"
CAM_DEFAULT = "cam"


def _s():
    return C2.T("scene")["camera3d"]


def _ensure_layer(st, name, kind="vector"):
    import ops as OPS
    return OPS.ensure_layer(st, name, kind)


def _camera(st, name):
    r = st.rulers.get(name) if name else None
    if not r or r.get("kind") != "perspective" or "camera" not in r:
        raise BadOp(f"no camera3d '{name}'", 'define it first: {"op": "camera3d", "name": "cam"}')
    return PS.Camera(r["camera"], st.w, st.h)


def _colour_fn(st, op):
    table = dict(PS.PALETTE_DEFAULT); table.update(C2.T("props")["prop3d"]["colours"]); c = op.get("colors") or {}
    def f(mat):
        v = c.get(mat, None) or mat
        if isinstance(v, str) and v.startswith("#"): return v
        if v in dict.keys(st.palette) or v in st.palette: return st.color(v)
        if isinstance(v, str) and v in table: return table[v]
        return table.get(mat, table["wood"]) if mat in table else "#8a8078"
    return f


def _light(op):
    return PS.unit(op.get("light3d", (-0.48, 0.74, -0.46)))   # estimated: upper-left, toward the viewer: the usual illustrator light


# ---------- building parts from a plain JSON spec (solid3d, component3d)
def _prim_part(spec, default_id="part"):
    pid = spec.get("id", default_id); k = spec.get("prim", "box"); mat = spec.get("material", "wood"); at = tuple(spec.get("at", (0, 0, 0)))
    pats = dict(spec.get("patterns") or {})
    if spec.get("pattern") and "top" not in pats: pats["top"] = spec["pattern"]
    if k == "box": p = PS.box(pid, float(spec.get("w", 1)), float(spec.get("h", 1)), float(spec.get("d", 1)), mat, at=at, patterns=pats)
    elif k == "plane":
        p = PS.box(pid, float(spec.get("w", 4)), 0.01, float(spec.get("d", 4)), mat, at=at, patterns=pats)
    elif k == "cylinder": p = PS.cylinder(pid, float(spec.get("r", 0.5)), float(spec.get("h", 1)), mat, r2=spec.get("r2"), at=at, n=int(spec.get("n", 32)))
    elif k in ("disc", "ellipse"):
        p = PS.disc(pid, float(spec.get("r", 0.5)), y=float(spec.get("y", 0.0)), material=mat)
    elif k == "lathe": p = PS.lathe(pid, spec["profile"], mat, hollow=spec.get("hollow"), at=at, n=int(spec.get("n", 40)))
    elif k == "prism": p = PS.prism(pid, spec["profile"], float(spec.get("depth", 1)), mat, at=at)
    elif k == "arch": p = PS.prism(pid, PS.arch_profile(float(spec.get("w", 1.2)), float(spec.get("h", 2.2)), thickness=float(spec.get("thickness", 0.15))), float(spec.get("depth", 0.3)), mat, at=at)
    elif k == "ramp": p = PS.ramp(pid, float(spec.get("w", 2)), float(spec.get("d", 3)), float(spec.get("h", 1)), mat, at=at, pattern=spec.get("pattern"))
    else: raise BadOp(f"unknown prim '{k}'", "box, cylinder, disc, arch, stairs, ramp, lathe, prism, plane")
    return p


def _make(st, op, name):
    """the Part list of an op (local coordinates), with instance-level part overrides applied"""
    if op.get("component"):
        comp = st.rulers.get(f"component:{op['component']}")
        if not comp: raise BadOp(f"no component3d '{op['component']}'", 'define it: {"op": "component3d", "name": ..., "parts": [...]}')
        parts = [_prim_part(s, s.get("id", f"p{i}")) for i, s in enumerate(comp["parts"])]
        for p, s in zip(parts, comp["parts"]):
            if s.get("rot"): p.transform(PS.rot_y(float(s["rot"])), [0, 0, 0])
    elif op["op"] == "solid3d" or (op["op"] == "repeat3d" and not op.get("type")):
        if op.get("prim") == "stairs":
            S = C2.T("props")["prop3d"]["stairs"]; parts = PS.stairs("flight", float(op.get("w", 1.0)), float(op.get("rise", S["rise"])), float(op.get("run", S["run"])), int(op.get("n", 8)), op.get("material", "wood"))
        else: parts = [_prim_part({k: v for k, v in op.items() if k != "at"} if st.engine_level >= 2 else op, "body")]       # level 2: _world_xf is the one place `at` applies (it was applied twice)
    elif op["op"] == "room3d": parts = C2.build_room3d(op)
    elif op["op"] == "building3d": parts = C2.build_building3d(op)
    else: parts = C2.build_prop3d(op["type"], op)
    edits = op.get("parts") or {}
    out = []
    for p in parts:
        e = edits.get(p.id) or {}
        if e.get("hide"): continue
        if e.get("material"):
            p.material = e["material"]
            for f in p.faces: f.material = e["material"]
        if "pattern" in e:
            for f in p.faces: 
                if f.name in ("top", "front") or (f.normal[1] > 0.5): f.pattern = e["pattern"]
        if "rot" in e:
            c = p.hulls[0][0]; R = PS.rot_y(float(e["rot"])); p.transform(R, c - R @ c)
        if "offset" in e: p.transform(np.eye(3), np.asarray(e["offset"], float))
        if "wear" in e: p.wear_override = float(e["wear"])
        out.append(p)
    unknown = [k for k in edits if not any(q.id == k for q in parts)]
    if unknown: st.problem("PROP_UNKNOWN_PART", name, f"parts override names {unknown}, not parts of this object", "ids: " + ", ".join(sorted(q.id for q in parts)[:30]))
    return out


# ---------- placing and drawing
def _rec_name(cam, name): return f"solid:{cam}:{name}"


def _support_lookup(st, cam_name, ref):
    """"table.top" -> (support polygon Nx3, target entity name, y) from the record of the solid that offers it; reads are dependencies"""
    obj, _, sup = str(ref).partition(".")
    rec = st.rulers.get(_rec_name(cam_name, obj))
    if not rec: raise BadOp(f"on: no solid '{obj}' with a support", "name a solid drawn earlier with this camera")
    sups = rec.get("supports") or {}
    if not sups: raise BadOp(f"on: '{obj}' offers no support surface")
    key = sup or next(iter(sups))
    if key not in sups: raise BadOp(f"on: '{obj}' has no support '{key}'", f"has: {', '.join(sups)}")
    poly = np.asarray(sups[key], float)
    return poly, obj, float(poly[:, 1].mean())


def _world_xf(st, op, cam_name):
    """(rotation, translation) of an object's local frame, resolving 'on' against a support"""
    R = PS.rot_y(float(op.get("rot", 0)))
    tilt = op.get("tilt")
    if tilt: R = R @ PS.rot_x(float(tilt[0])) @ PS.rot_z(float(tilt[1]))
    at = list(op.get("at", [0, 0, 0]))
    if len(at) == 2: at = [at[0], 0.0, at[1]]
    on = op.get("on")
    if on:
        poly, obj, y0 = _support_lookup(st, cam_name, on)
        cx, cz = float(poly[:, 0].mean()), float(poly[:, 2].mean()); du, dv = (op.get("at_on") or (0, 0))[:2]
        at = [cx + float(du), y0, cz + float(dv)]
    return R, np.asarray(at, float), on


def _hull_list(p):
    return [[np.round(c, 5).tolist(), np.round(ax, 5).tolist(), np.round(h, 5).tolist()] for c, ax, h in p.hulls]


def _aabb(p):
    C = np.vstack([PS.hull_corners(h) for h in p.hulls])
    return [C.min(0).round(5).tolist(), C.max(0).round(5).tolist()]


def _prop_px(parts, cam, ppu):
    ys = []
    for p in parts:
        for h in p.hulls:
            r = cam.project(PS.hull_corners(h)); ys.append(r[:, 1])
    if not ys: return 0.0
    y = np.concatenate(ys); return float(y.max() - y.min()) * ppu


def _lod(op, parts, cam, ppu):
    v = op.get("lod", "auto")
    if v != "auto": return int(v)
    px = _prop_px(parts, cam, ppu); a, b = _s()["lod_px"]
    return 0 if px >= a else 1 if px >= b else 2


class _Order:
    """adapter so sort_parts sees a stored item as a Part (only hulls are read)"""
    __slots__ = ("hulls",)
    def __init__(self, hulls): self.hulls = hulls


def _hulls_of(p3d): return [(np.asarray(h[0], float), np.asarray(h[1], float), np.asarray(h[2], float)) for h in p3d["hulls"]]


def _resort(st, L, cam_name, cam):
    """re-order this camera's items in the layer: nearest on top. Other items keep their slots."""
    items = list(L.items)                                     # (a traced read: an object drawn later re-sorts the ones already there)
    slots = [i for i, it in enumerate(items) if isinstance(it.get("spec"), dict) and (it["spec"].get("p3d") or {}).get("camera") == cam_name]
    if len(slots) < 2: return
    groups = {}; nodes = []
    for i in slots:
        it = items[i]; s = it["spec"]["p3d"].get("sticky")
        if s:
            if s not in groups: groups[s] = {"hulls": [], "members": [], "bbox": list(it["spec"]["p3d"]["bbox"])}; nodes.append(groups[s])
            g = groups[s]; g["hulls"] += _hulls_of(it["spec"]["p3d"]); g["members"].append(it)
            b = it["spec"]["p3d"]["bbox"]; g["bbox"] = [min(g["bbox"][0], b[0]), min(g["bbox"][1], b[1]), max(g["bbox"][2], b[2]), max(g["bbox"][3], b[3])]
        else: nodes.append({"hulls": _hulls_of(it["spec"]["p3d"]), "members": [it], "bbox": it["spec"]["p3d"]["bbox"]})
    order = PS.sort_parts([_Order(n["hulls"]) for n in nodes], cam, [n["bbox"] for n in nodes])
    flat = [m for k in order for m in nodes[k]["members"]]
    for pos, it in zip(slots, flat): list.__setitem__(L.items, pos, it)
    L.touch()


def _depth_weight(w, cam, p):
    d = max(float(np.linalg.norm(cam.eye - h[0])) for h in p.hulls)
    return w * float(np.clip((4.0 / max(d, 0.2)) ** 0.4, 0.55, 1.6))        # estimated: nearer solids carry a heavier line (depth reads through line weight)


def _warn_if_off_canvas(st, parts, cam, name):
    """a prop the camera cannot see renders as nothing, silently (a positive pitch looks UP: negative looks down at a table). Say so instead."""
    C = np.vstack([PS.hull_corners(h) for p in parts for h in p.hulls]); xy = cam.project(C)
    if np.any(xy[:, 0] > 0) and np.any(xy[:, 0] < st.w) and np.any(xy[:, 1] > 0) and np.any(xy[:, 1] < st.h): return
    st.problem("CAMERA_MISSES_PROP", name, f"'{name}' projects entirely off the canvas with this camera (pitch {cam.pitch:g})", "camera3d pitch is positive UP and negative DOWN: to look down at a table use a negative pitch, or aim it with look_at", "WARN")


def _deposit(st, op, parts, name, kind):
    cam_name = op.get("camera", CAM_DEFAULT); cam = _camera(st, cam_name); R, t, on = _world_xf(st, op, cam_name)
    for p in parts: p.transform(R, t)
    if on or op.get("tilt"):   # a lying or tilted object rests on its lowest point, not its local origin
        low = min(float(PS.hull_corners(h)[:, 1].min()) for p in parts for h in p.hulls)
        drop = (float(_support_lookup(st, cam_name, on)[2]) if on else t[1]) - low
        for p in parts: p.transform(np.eye(3), np.array([0.0, drop, 0.0]))
    if op.get("mode") == "blockin": return _blockin(st, op, parts, name, cam)
    _warn_if_off_canvas(st, parts, cam, name)
    cf = _colour_fn(st, op); light = _light(op); layer = op.get("layer", LAYER_DEFAULT); L = _ensure_layer(st, layer)
    lod = _lod(op, parts, cam, st.ppu); w0 = float(op.get("weight", st.weights.get("detail", 1.0)))
    hand = float(op.get("hand", 0.3)); wear_amt = float(op.get("wear", 0))
    rid = SC.current_op(st); item_ids = []; part_info = {}; ground_ys = []
    ent = {"kind": "environment" if kind in ("room", "building") else "object" if kind == "solid" else "prop",
           "name": name, "attrs": {"type": op.get("type") or op.get("prim") or kind, "camera": cam_name}, "material": op.get("material") or None}
    SC.define(st, name, {k: v for k, v in ent.items() if v is not None}, rid)
    sticky = f"{name}" if op.get("hold") else None
    for p in parts:
        lo, hi = _aabb(p); part_info[p.id] = {"aabb": [lo, hi], "detail": p.detail, "joins": p.joins or []}
        if lod > 0 and p.detail >= 3 - lod: continue
        wr = getattr(p, "wear_override", wear_amt) if lod == 0 else 0.0
        r = PS.render_part(p, cam, cf, light, weight=_depth_weight(w0, cam, p) * (1.35 if lod == 2 else 1.0), lod=lod, hand=hand if lod == 0 else 0.0, ink=_ink(st), wear=wr, tone_floor="shadow" if kind in ("room", "building") else None)
        if r is None: continue
        iid = f"{name}.{p.id}"; pcs = r["fills"] + r["lines"] + r["outer"]
        bbox = list(r["geom"].bounds)
        spec = {"p3d": {"camera": cam_name, "part": p.id, "hulls": _hull_list(p), "bbox": [round(v, 2) for v in bbox], "sticky": sticky,
                        "hull_corners": np.round(np.vstack([PS.hull_corners(h) for h in p.hulls]), 4).tolist(), "hull_xy": _hull_xy(p, cam)},
                "kind": kind, "material": p.material}
        it = {"id": iid, "kind": "material", "spec": spec, "pieces": pcs, "centre": None, "geom": r["geom"], "color": None}
        _put(st, L, it); item_ids.append(iid)
        SC.define(st, f"{name}.{p.id}", {"kind": "object" if kind == "solid" else "prop", "name": p.id, "parent": name, "material": p.material}, rid)
        SC.add_link(st, f"{name}.{p.id}", iid, "base", None, rid)
    foot = np.vstack([PS.hull_corners(h)[:, [0, 2]] for p in parts for h in p.hulls]) if parts else np.zeros((1, 2))
    world_y = [float(PS.hull_corners(h)[:, 1].min()) for p in parts for h in p.hulls] or [0.0]; base_y = min(world_y)
    all_h = [(PS.hull_corners(h)[:, 1].max()) for p in parts for h in p.hulls]; top_y = float(max(all_h)) if all_h else base_y
    fp_hull = unary_union([Point(a, b).buffer(1e-3) for a, b in foot]).convex_hull
    fp_xz = list(fp_hull.exterior.coords) if fp_hull.geom_type == "Polygon" else [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    if kind not in ("room", "building") and not op.get("float") and op.get("shadow", True):
        touching = [p for p in parts if min(float(PS.hull_corners(h)[:, 1].min()) for h in p.hulls) <= base_y + 0.02]   # only what really stands on the surface casts a contact shadow
        shapes = []
        for p in touching:
            pts = np.vstack([PS.hull_corners(h)[:, [0, 2]] for h in p.hulls]); hull_ = unary_union([Point(a_, b_).buffer(1e-3) for a_, b_ in pts]).convex_hull
            c_ = np.asarray(hull_.centroid.coords[0]); ext = np.asarray(hull_.exterior.coords) if hull_.geom_type == "Polygon" else pts
            shapes.append(Polygon(c_ + (ext - c_) * 1.3).buffer(0))
        g_w = unary_union(shapes) if shapes else None
        if on and g_w is not None:
            sup, obj, sy = _support_lookup(st, cam_name, on)
            g_w = g_w.intersection(Polygon(sup[:, [0, 2]]).buffer(0))
        g, ring = None, None
        if g_w is not None and not g_w.is_empty:
            polys = [g_w] if g_w.geom_type == "Polygon" else [q for q in g_w.geoms if q.geom_type == "Polygon"]
            prs = []
            for q in polys:
                ring_ = np.array([[x, base_y + 0.0008, z] for x, z in np.asarray(q.exterior.coords)[:-1]], float); ring = ring_ if ring is None else np.vstack([ring, ring_])
                pr = cam.project_ring(ring_)
                if pr is not None and PS._poly(pr) is not None: prs.append(PS._poly(pr))
            if prs: g = unary_union(prs)
        if g is not None:
            sid = f"{name}.shadow"
            sh_hull = [((ring.mean(0)), np.eye(3), np.array([np.ptp(ring[:, 0]) / 2 + 1e-3, 1e-3, np.ptp(ring[:, 2]) / 2 + 1e-3]))]
            sp = {"p3d": {"camera": cam_name, "part": "shadow", "hulls": [[np.round(sh_hull[0][0], 5).tolist(), np.eye(3).tolist(), np.round(sh_hull[0][2], 5).tolist()]], "bbox": list(g.bounds), "sticky": None, "hull_corners": ring.tolist()}, "kind": "shadow"}
            _put(st, L, {"id": sid, "kind": "material", "spec": sp, "pieces": [(g, "#1d1520", float(op.get("shadow_opacity", 0.34)))], "centre": None, "geom": g, "color": None})
            SC.add_link(st, name, sid, "cast", name, rid)
    if op.get("hold"): _hold(st, op, parts, name, cam, L, cam_name, sticky, rid, item_ids)
    _resort(st, L, cam_name, cam)
    supports = {}
    for p in parts:
        for sname, poly in p.support.items():
            key = sname if sname not in supports else f"{p.id}.{sname}"
            supports[key] = np.round(poly, 4).tolist()
    target = None
    if on:
        _, target, sy = _support_lookup(st, cam_name, on)
        SC.ensure(st, target, rid)
        SC.relate(st, name, "supported_by", target, {"plane_y": sy, "support": str(on)}, rid)
    joins = _joins(parts, part_info, name)
    rec = {"kind": "solid", "camera": cam_name, "name": name, "type": op.get("type") or op.get("prim") or kind, "family": kind, "on": on,
           "float": bool(op.get("float")), "base_y": round(base_y, 4), "top_y": round(top_y, 4), "size_m": round(max(top_y - base_y, float(np.ptp(foot[:, 0])) if op.get("tilt") else 0, float(np.ptp(foot[:, 1])) if op.get("tilt") else 0), 4), "at": t.round(4).tolist(), "rot": float(op.get("rot", 0)),
           "foot": np.round(fp_xz, 4).tolist(), "supports": supports, "parts": part_info, "items": item_ids, "joins": joins, "lod": lod, "layer": layer,
           "support_plane": sy if on else None, "support_poly": None, "hold": op.get("hold") and _hold_rec(op, parts, cam)}
    if on:
        sup, _, _ = _support_lookup(st, cam_name, on); rec["support_poly"] = np.round(sup[:, [0, 2]], 4).tolist()
    st.rulers[_rec_name(cam_name, name)] = rec
    for a in joins:
        if a["a_entity"] and a["b_entity"] and a["a_entity"] in st.entities and a["b_entity"] in st.entities:
            SC.relate(st, a["a_entity"], "attached_to", a["b_entity"], {"kind": a["kind"], "gap_m": a["gap_m"]}, rid)
    st.op_info.update({"camera": cam_name, "parts": len(item_ids), "lod": lod, "supports": sorted(supports)[:20], "base_y": rec["base_y"], "item_ids": item_ids[:60]})
    return rec


def _hull_xy(p, cam):
    xy = cam.project(np.vstack([PS.hull_corners(h) for h in p.hulls]))
    return [round(float(xy[:, 0].min()), 2), round(float(xy[:, 1].min()), 2), round(float(xy[:, 0].max()), 2), round(float(xy[:, 1].max()), 2)]


def _ink(st):
    try: return st.color("ink")
    except Exception: return "#1d1520"


def _put(st, L, it):
    import ops as OPS
    OPS.put_item(st, L, it)


def _joins(parts, info, name=""):
    """check each recorded functional join against the actual geometry: gap between the two parts' boxes"""
    byid = {p.id: p for p in parts}; out = []
    for p in parts:
        for j in p.joins or []:
            a, b = j.get("a"), j.get("b"); pa, pb = byid.get(a), byid.get(b)
            if pa is None or pb is None: continue
            la, ha = (np.asarray(v) for v in info[a]["aabb"]); lb, hb = (np.asarray(v) for v in info[b]["aabb"])
            gap = float(np.linalg.norm(np.maximum(0, np.maximum(lb - ha, la - hb))))
            out.append({"a": a, "b": b, "kind": j.get("kind", "fixed"), "gap_m": round(gap, 4), "a_entity": f"{name}.{a}", "b_entity": f"{name}.{b}"})
    return out


def _hold_rec(op, parts, cam):
    h = op["hold"]; p = next((q for q in parts if q.id == h.get("part")), None)
    return {"part": h.get("part"), "L_m": float(h.get("L_m", 0.18)), "grip_diam_L": getattr(p, "grip_diam_L", None)}


def _hold(st, op, parts, name, cam, L, cam_name, sticky, rid, item_ids):
    """a hand around a named part: weapons.grip_hand gives a back layer and a finger layer, so the prop passes THROUGH the hand. Both are sticky with the prop."""
    import weapons as WP
    h = op["hold"]; p = next((q for q in parts if q.id == h.get("part")), None)
    if p is None: raise BadOp(f"hold: no part '{h.get('part')}'", ", ".join(sorted(q.id for q in parts)))
    c, ax, hx = p.hulls[0]; axis = ax[:, int(np.argmax(hx))]; t = float(h.get("t", 0.5))
    P = c + axis * (t - 0.5) * 2 * float(hx.max()); Q = P + axis * 0.05
    a, b = cam.project(np.array([P, Q]))
    scale = cam.scale_at(P); Lm = float(h.get("L_m", 0.18)); L_screen = Lm * scale
    d = (b - a); d = d / (np.hypot(*d) or 1)
    side = int(h.get("side", 1)); skin = _colour_fn(st, op)(h.get("skin", "skin"))
    if op.get("colors") and "skin" in op["colors"]: skin = _colour_fn(st, op)("skin")
    if st.engine_level >= 2: back, fingers, thumb, lines = WP.grip_hand3d(tuple(a), tuple(d), L_screen, side="r" if side > 0 else "l", radius=float(h.get("radius", .1)))      # level 2: the 3D hand; the paddle stays for older documents
    else: back, fingers, thumb, lines = WP.grip_hand(tuple(a), tuple(d), L_screen / 0.7, side=side, L=L_screen, detail=True)
    ink = _ink(st); w = max(0.6, st.weights.get("detail", 1.0))
    def outl(g, wd): return [(ring.buffer(wd / 2), ink, 1.0) for ring in PS._rings(g)]
    b_id, f_id = f"{name}.grip_back", f"{name}.grip_front"
    bbox = list(unary_union([back, fingers, thumb]).bounds)
    base = lambda pnm: {"p3d": {"camera": cam_name, "part": pnm, "hulls": _hull_list(p), "bbox": [round(v, 2) for v in bbox], "sticky": sticky, "hull_corners": []}, "kind": "hold"}
    _put(st, L, {"id": b_id, "kind": "material", "spec": base("grip_back"), "pieces": [(back, PS.toned(skin, "shadow"), 1.0)] + outl(back, w), "centre": None, "geom": back, "color": None})
    # the back goes first and the fingers last: sticky members keep this order (back layer drawn before the prop's items inside the group)
    items = list(raw_items(L)); bi = next(i for i, it in enumerate(items) if it["id"] == b_id)
    it = items.pop(bi); first = min(i for i, x in enumerate(items) if (x.get("spec", {}).get("p3d") or {}).get("sticky") == sticky)
    items.insert(first, it)
    for k, it2 in enumerate(items): list.__setitem__(L.items, k, it2)
    pcs = [(fingers, skin, 1.0)] + outl(fingers, w) + [(thumb, skin, 1.0)] + outl(thumb, w)
    pcs += [(PS.line_shape(np.asarray(l), w * 0.5), ink, 1.0) for l in lines]
    _put(st, L, {"id": f_id, "kind": "material", "spec": base("grip_front"), "pieces": [x for x in pcs if x[0] is not None], "centre": None, "geom": unary_union([fingers, thumb]), "color": None})
    SC.define(st, f"{name}.hand", {"kind": "body_part", "name": "hand", "parent": name}, rid)
    SC.add_link(st, f"{name}.hand", b_id, "base", None, rid); SC.add_link(st, f"{name}.hand", f_id, "base", None, rid)
    st.op_info["grip"] = {"L_units": round(L_screen, 2), "part": p.id, "at": [round(float(v), 2) for v in a]}
    st.op_info["grip_diam_L"] = round(2 * float(np.sort(hx)[:2].mean()) / Lm, 3)
    p.grip_diam_L = st.op_info["grip_diam_L"]


def _blockin(st, op, parts, name, cam):
    """optional 3D construction aid: every edge of the solids as a light wire on a guide layer, reprojected with the camera"""
    L = _ensure_layer(st, op.get("layer", "persp_blockin"), "guide"); col = op.get("guide_color", "#2f7fd0"); w = float(op.get("weight", 0.7)); pieces = []
    for p in parts:
        for f in p.faces:
            r = cam.project_ring(f.verts)
            if r is None or len(r) < 2: continue
            closed = np.vstack([r, r[:1]])
            s = PS.line_shape(closed, w)
            if s is not None: pieces.append((s, col, 0.7))
    _put(st, L, {"id": f"blockin_{name}", "kind": "guide", "spec": {"camera": op.get("camera", CAM_DEFAULT)}, "pieces": pieces, "centre": None, "geom": None})
    st.op_info["blockin_faces"] = len(pieces)
    return None


# ---------- ops
def h_camera3d(st, op, oid):
    name = op.get("name", CAM_DEFAULT); S = _s(); presets = S["presets"]; preset = op.get("preset", S["default_preset"])
    if preset not in presets: raise BadOp(f"unknown camera preset '{preset}'", f"presets: {', '.join(presets)}")
    p = presets[preset]; spec = {k: op[k] for k in ("eye", "yaw", "pitch", "roll", "fov", "projection", "shift", "ortho_scale", "near", "look_at") if k in op}
    spec["name"] = name
    spec["preset"] = preset
    if not (st.engine_level >= 2 and "eye" in op and "height" not in op): spec["height"] = float(op.get("height", p["height_m"]))      # level 2: an eye given without height keeps its own y
    spec["horizon_frac"] = float(op.get("horizon_frac", p["horizon_frac"]))
    if "horizon_frac" in op: spec["horizon_locked"] = True
    if "look_at" in op: spec["horizon_frac"] = float(op.get("horizon_frac", 0.5))
    cam = PS.Camera(spec, st.w, st.h); V = cam.axis_vps()
    vps = [list(v) for v in V.values() if v is not None]
    if not vps: vps = [[st.w / 2, cam.horizon_y() if cam.horizon_y() is not None else st.h / 2]]
    for k, v in V.items():
        if v is not None: st.anchors[f"{name}.vp_{k}"] = (float(v[0]), float(v[1]))
    hy = cam.horizon_y()
    if hy is not None:
        st.anchors[f"{name}.horizon_l"] = (0.0, float(hy)); st.anchors[f"{name}.horizon_r"] = (float(st.w), float(hy))
    st.rulers[name] = {"kind": "perspective", "vps": vps, "camera": spec, "horizon_y": hy, "points": sum(1 for v in V.values() if v is not None), "fov": cam.fov}
    st.op_info.update({"camera": name, "vps": {k: (list(v) if v else None) for k, v in V.items()}, "horizon_y": hy, "points": st.rulers[name]["points"], "projection": cam.projection, "f": round(cam.f, 2)})


def h_persp_guides(st, op, oid):
    cam_name = op.get("camera", CAM_DEFAULT); cam = _camera(st, cam_name); L = _ensure_layer(st, op.get("layer", "persp_guides"), "guide"); col = "#3d8fd6"; pcs = []
    w = float(op.get("weight", 0.5))
    hy = cam.horizon_y()
    if op.get("horizon", True) and hy is not None and cam.straight:
        pcs.append((LineString([(0, hy), (st.w, hy)]).buffer(w), "#d98c3d", 0.9))
    elif op.get("horizon", True) and not cam.straight:
        pts = cam.project_segment([cam.eye[0] - 30, cam.eye[1], cam.eye[2] + 1], [cam.eye[0] + 30, cam.eye[1], cam.eye[2] + 1], segs=30)
        if pts is not None: pcs.append((LineString(pts).buffer(w), "#d98c3d", 0.9))
    n = int(op.get("vp_lines", 16))
    for k, v in cam.axis_vps().items():
        if v is None: continue
        pcs.append((Point(v).buffer(4 * w).exterior.buffer(w / 2), "#16a085", 1.0))
        if n:
            for a in np.linspace(0, 2 * math.pi, n, endpoint=False):
                q = (v[0] + math.cos(a) * 3 * st.w, v[1] + math.sin(a) * 3 * st.w)
                pcs.append((LineString([v, q]).buffer(w * 0.4), col, 0.35))
    g = op.get("grid")
    if g:
        y0 = float(g.get("y", 0)); s = float(g.get("spacing", 1)); e = float(g.get("extent", 20)); o = cam.eye; x0 = round(o[0] / s) * s
        for x in np.arange(x0 - e, x0 + e + s, s):
            p = cam.project_segment([x, y0, o[2] + cam.near * 2], [x, y0, o[2] + e])
            if p is not None: pcs.append((LineString(p).buffer(w * 0.35), col, 0.5))
        for z in np.arange(round(o[2]) , o[2] + e + s, s):
            if z <= o[2] + cam.near * 2: continue
            p = cam.project_segment([x0 - e, y0, z], [x0 + e, y0, z])
            if p is not None: pcs.append((LineString(p).buffer(w * 0.35), col, 0.5))
    _put(st, L, {"id": op.get("id", f"guides_{cam_name}"), "kind": "guide", "spec": {"camera": cam_name}, "pieces": pcs, "centre": None, "geom": None})
    st.op_info["guide_pieces"] = len(pcs)


def _named(op):
    n = op.get("name") or op.get("id")
    if not n: raise BadOp(f"{op['op']} needs a name", '{"op": "prop3d", "name": "chair1", ...}')
    return n


def h_solid3d(st, op, oid):
    name = _named(op); parts = _make(st, op, name); _deposit(st, op, parts, name, "solid")


def h_prop3d(st, op, oid):
    name = _named(op); parts = _make(st, op, name); _deposit(st, op, parts, name, "prop")


def h_room3d(st, op, oid):
    name = _named(op); parts = _make(st, op, name); _deposit(st, op, parts, name, "room")


def h_building3d(st, op, oid):
    name = _named(op); parts = _make(st, op, name); _deposit(st, op, parts, name, "building")


def h_repeat3d(st, op, oid):
    """the same solid or prop at equal real spacing; screen spacing shrinks by itself toward the VP and the steps are reported"""
    name = _named(op); n = int(op.get("count", 4)); step = np.asarray(op.get("step", (1.0, 0, 0)), float); at0 = np.asarray(op.get("at", (0, 0, 0)), float); pts = []
    for i in range(n):
        o2 = dict(op, op="solid3d" if not op.get("type") else "prop3d", name=f"{name}_{i}", at=(at0 + step * i).tolist()); o2.pop("count", None); o2.pop("step", None)
        parts = _make(st, o2, o2["name"]); rec = _deposit(st, o2, parts, o2["name"], "solid" if not op.get("type") else "prop"); pts.append(rec["at"])
    cam = _camera(st, op.get("camera", CAM_DEFAULT)); xy = cam.project(np.asarray(pts))
    st.rulers[f"repeat:{op.get('camera', CAM_DEFAULT)}:{name}"] = {"kind": "repeat", "camera": op.get("camera", CAM_DEFAULT), "name": name, "world": [np.round(p, 4).tolist() for p in pts], "step_m": float(np.linalg.norm(step))}
    st.op_info.update({"repeat": name, "step_m": float(np.linalg.norm(step)), "screen": np.round(xy, 2).tolist()})


def h_component3d(st, op, oid):
    name = _named(op); parts = op.get("parts")
    if not isinstance(parts, list) or not parts: raise BadOp("component3d needs a parts list", '{"op":"component3d","name":"stoolC","parts":[{"id":"seat","prim":"cylinder",...}]}')
    st.rulers[f"component:{name}"] = {"kind": "component", "name": name, "parts": parts}
    st.op_info["component"] = name


def h_persp_lines(st, op, oid):
    name = _named(op); cam_name = op.get("camera", CAM_DEFAULT); out = {}
    for g, spec in (op.get("groups") or {}).items():
        segs = [list(map(lambda p: list(map(float, p)), s)) for s in spec.get("segments", [])]
        for iid in spec.get("items", []):
            L, it = st.find_item(iid)
            if it.get("centre"):
                c = it["centre"][0]
                pts = c["points"] if isinstance(c, dict) else c
                segs.append([list(map(float, pts[0])), list(map(float, pts[-1]))])
            elif it.get("geom") is not None:
                x0, y0, x1, y1 = it["geom"].bounds; segs.append([[x0, y0], [x1, y1]])
        out[g] = {"axis": spec.get("axis", "free"), "incline": bool(spec.get("incline")), "segments": segs}
    st.rulers[f"lines:{cam_name}:{name}"] = {"kind": "lines", "camera": cam_name, "name": name, "groups": out}
    st.op_info["groups"] = {g: len(v["segments"]) for g, v in out.items()}


def h_persp_place(st, op, oid):
    """where a figure stands in this camera's world: anchors for the figure op, and the record the scale and contact checks compare a figure against"""
    name = _named(op); cam_name = op.get("camera", CAM_DEFAULT); cam = _camera(st, cam_name); h = float(op.get("height_m", _s()["figure_height_m"]))
    at = list(op.get("at", [0, 0, 0]));
    if len(at) == 2: at = [at[0], 0, at[1]]
    if op.get("on"):
        poly, obj, y0 = _support_lookup(st, cam_name, op["on"]); at[1] = y0
    foot = np.asarray(at, float); head = foot + np.array([0, h, 0]); xy = cam.project(np.array([foot, head]))
    st.anchors[f"place.{name}.foot"] = (float(xy[0, 0]), float(xy[0, 1])); st.anchors[f"place.{name}.head"] = (float(xy[1, 0]), float(xy[1, 1]))
    stature = float(np.hypot(*(xy[1] - xy[0])))
    st.rulers[f"place:{cam_name}:{name}"] = {"kind": "place", "camera": cam_name, "name": name, "foot": foot.tolist(), "height_m": h, "stature": round(stature, 3), "foot_xy": xy[0].round(3).tolist(), "head_xy": xy[1].round(3).tolist()}
    st.op_info.update({"foot": st.anchors[f"place.{name}.foot"], "head": st.anchors[f"place.{name}.head"], "stature": round(stature, 2)})


HANDLERS = {"camera3d": h_camera3d, "persp_guides": h_persp_guides, "solid3d": h_solid3d, "repeat3d": h_repeat3d, "prop3d": h_prop3d, "room3d": h_room3d,
            "building3d": h_building3d, "component3d": h_component3d, "persp_lines": h_persp_lines, "persp_place": h_persp_place}
