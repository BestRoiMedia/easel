"""landscape ops (spec section 24): terrain, water, cliffs, trees, plants, rocks, clouds, buildings on the ground, foreground framing and story details, all in world metres through a camera3d.
Every op is an explicit drawing op: it deposits ordinary vector items (polygons with colours), one entity per object, in a shared `landscape` layer sorted by depth.
A change of camera, season or time re-runs through `easel.py update`. Construction values are estimated (see landscape.py header); this file holds no numbers of its own beyond item keys.
"""
import math
import numpy as np
import shapely
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from core import BadOp, raw_items
import landscape as LS
import perspective as PS
import scene as SC

OP_DOC = r"""
LANDSCAPE (world metres, on one camera3d; every entity below is its own item set and `update`-able; `land_env` first)
 land_env   {"camera": "cam", "time": "day|morning|evening|night|overcast", "season": "spring|summer|autumn|winter", "place": "small_town"|null, "sun": [x,y,z] (toward the light), "haze_m": 900, "lines": 0, "materials": {name: "#hex"}, "sky": {zenith|mid|horizon|haze: hex}}
 terrain3d  {"camera", "name": "land", "base": 0, "slope": {"dir": [dx,dz], "rate": .04}, "hills": [{"at": [x,z], "h": 12, "r": [rx,rz], "rot": 0, "sharp": 1}], "ridges": [{"line": [[x,z],..], "h": 90, "r": 120, "rough": .3}],
            "noise": [{"amp": .5, "wl": 14}], "channels": [{"line": [...], "w": 6, "depth": 3}], "cliffs": [{"line": [...], "to": -2, "w": 3, "side": 1}] (or "drop": m), "pads": [{"at","w","d","rot","y"}], "water": {"level": 0},
            "patches": [{"poly": [[x,z],..], "material": "field"}], "eye_clear": 1.6 (shifts the land so the ground under the camera is this far below the eye), "snowline": m, "beach_m": .9, "far": m, "cell": 9 (units per cell), "tufts": 1 | 0, "tuft_spacing": 30, "contrast": 3, "seed": 3}
            items land.bNN, entities land.near/mid/far
 sky3d      {"camera", "name": "sky", "steps": 64, "sun_r": units, "stars": bool, "seed"}                 cloud3d {"camera", "name", "kind": "cumulus|stratus|cirrus", "alt": m, "at": [x,z], "size": [w,h], "count": n, "spread": [w,d], "puffs", "seed"}
 water3d    {"camera", "name": "water", "terrain": "land", "level": m, "reflect": "all"|[names]|false, "chop": .45, "swell": [dx,dz], "ripples": 1, "foam": .7}
 path3d     {"camera", "name", "terrain", "points": [[x,z],..], "w": 2, "wander": .22, "material": "dirt"}   cliff3d {"camera", "name", "terrain", "index": 0, "strata": 6, "talus": n, "chunk": 10}
 tree3d     {"camera", "name", "terrain", "species": "oak|birch|pine|poplar|willow|palm|dead", "at": [x,z], "h": 18, "seed": 1, "variant": 0, "rot": 0, "lod": "auto"|0-3, "tone": 0}   seed fixes structure, variant changes detail only
 plant3d    {"camera", "name", "terrain", "species": "fern|grass|reed|bush|wildflower", "at": [x,z], "h": .7, "count": 1, "spread": m, "seed"}
 rock3d     {"camera", "name", "terrain", "at": [x,z], "size": [w,h,d], "rot", "seed", "variant", "bedding": deg, "joint": deg, "fracture": 1, "sink": .15, "moss": .5}
 scatter3d  {"camera", "name", "terrain", "kind": "tree|plant|rock", "species": {"pine": 3, "birch": 1}, "region": [[x,z],..], "count": n, "spacing": m, "h": [a,b], "avoid": [names], "seed"}
            each instance is its own entity name.i0..; repeated copies get their own seed, so a wood is many individuals, not stamps
 site3d     {"camera", "name", "terrain", "at": [x,z], "rot", building3d keys (w,d,h,bays,roof,chimney,steps,...), "apron": 1.8, "materials": {"brick": "#hex"}}  building3d seated on the ground: stone plinth, cut-and-fill apron, cast shadow; door anchor site.NAME.door
 frame3d    {"camera", "name", "kind": "bough|trunk|grass|rock", "side": "top_left|top_right|left|right|bottom", "reach", "droop", "tone": -1.1, "depth": 1.5, "seed"}    foreground framing, cropped by the frame (Fowler FG_PARTIAL)
 story3d    {"camera", "name": "details", "brief": "text", "terrain", "path": NAME, "site": NAME, "water": NAME, "limit": 4, "seed"}     chooses details from the brief's words and places them; each entity carries its reason
"""

LAYER_DEFAULT = "landscape"
_GRIDS = {}


def _layer(st, op):
    import ops as OPS
    return OPS.ensure_layer(st, op.get("layer", LAYER_DEFAULT), "vector")


def _camera(st, name):
    r = st.rulers.get(name) if name else None
    if not r or r.get("kind") != "perspective" or "camera" not in r:
        raise BadOp(f"no camera3d '{name}'", 'define it first: {"op": "camera3d", "name": "cam"}')
    return PS.Camera(r["camera"], st.w, st.h)


def _env(st, cam_name):
    r = st.rulers.get(f"landenv:{cam_name}")
    try: return LS.Env(r["spec"] if r else {})
    except ValueError as e: raise BadOp(str(e), "times: day, morning, evening, night, overcast; seasons: spring, summer, autumn, winter")


def _named(op):
    n = op.get("name") or op.get("id")
    if not n: raise BadOp(f"{op['op']} needs a name", f'{{"op": "{op["op"]}", "name": "oak1", ...}}')
    return n


def _terrain(st, cam_name, tname, required=True):
    r = st.rulers.get(f"land:{cam_name}:{tname}")
    if r is None or r.get("type") != "terrain":
        if not required: return None, None
        raise BadOp(f"no terrain3d '{tname}' on camera '{cam_name}'", 'draw it first: {"op": "terrain3d", "name": "land", ...}')
    return LS.Terrain(r["spec"]), r


def _grid(cam, T, rec):
    import json
    sp = rec["spec"]; key = json.dumps([cam.spec, sp, cam.W, cam.H], sort_keys=True, default=str)
    g = _GRIDS.get(key)
    if g is None:
        g = LS.Grid(cam, T, sp.get("far"), float(sp.get("cell", 9.0)), int(sp.get("band_rows", 5))); _GRIDS[key] = g
        if len(_GRIDS) > 6: _GRIDS.pop(next(iter(_GRIDS)))
    return g


def _ctx(st, op):
    cam_name = op.get("camera", "cam"); cam = _camera(st, cam_name); env = _env(st, cam_name)
    T, rec = None, None
    if op["op"] not in ("sky3d", "cloud3d", "frame3d", "land_env", "terrain3d"):
        T, rec = _terrain(st, cam_name, op.get("terrain", "land"), required=op["op"] not in ("tree3d", "rock3d", "plant3d") or len(op.get("at", ())) == 2)
    return cam_name, cam, env, T, rec


def _ground(T, at):
    if len(at) == 3: return np.asarray(at, float)
    if T is None: raise BadOp("a 2-value 'at' needs a terrain", 'draw terrain3d first, or give "at": [x, y, z]')
    return np.array([float(at[0]), T.y(at[0], at[1]), float(at[1])], float)


def _simplify_pieces(pieces):
    return [(g, c, o) for g, c, o in pieces if g is not None and not g.is_empty]


def _item(iid, pieces, geom, key, cam_name, name, kind, reflect, near=None, extra=None):
    pieces = _simplify_pieces(pieces)
    spec = {"land": {"camera": cam_name, "key": float(key), "owner": name, "kind": kind, "reflect": bool(reflect), "near": float(near if near is not None else key)}}
    if extra: spec["land"].update(extra)
    return {"id": iid, "kind": "material", "spec": spec, "pieces": pieces, "centre": None, "geom": geom, "color": None}


def _put(st, L, it):
    import ops as OPS
    OPS.put_item(st, L, it)


def _land_sort(st, L):
    """far to near, stable: the items of a layer that carry a depth key. Items without one keep their slots."""
    items = list(L.items); slots = [i for i, it in enumerate(items) if isinstance(it.get("spec"), dict) and "land" in it["spec"]]
    if len(slots) < 2: return
    srt = sorted((items[i] for i in slots), key=lambda it: -it["spec"]["land"]["key"])
    for pos, it in zip(slots, srt): list.__setitem__(L.items, pos, it)
    L.touch()


def _entity(st, name, kind, attrs, parent=None):
    rid = SC.current_op(st); spec = {"kind": kind, "name": name.split(".")[-1], "attrs": attrs}
    if parent: spec["parent"] = parent
    SC.define(st, name, spec, rid)
    return rid


def _link(st, ent, iid, role="base", rid=None):
    SC.add_link(st, ent, iid, role, None, rid if rid is not None else SC.current_op(st))


def _record(st, cam_name, name, typ, **kw):
    st.rulers[f"land:{cam_name}:{name}"] = dict(kind="land", type=typ, camera=cam_name, name=name, **kw)


# ---------- environment
def h_land_env(st, op, oid):
    cam_name = op.get("camera", "cam")
    if not st.rulers.get(cam_name): raise BadOp(f"no camera3d '{cam_name}'")
    spec = {k: v for k, v in op.items() if k not in ("op", "camera", "id", "cause", "entity", "role", "depends")}
    try: e = LS.Env(spec)
    except ValueError as err: raise BadOp(str(err), "times: day, morning, evening, night, overcast; seasons: spring, summer, autumn, winter")
    st.rulers[f"landenv:{cam_name}"] = {"kind": "landenv", "camera": cam_name, "spec": spec}
    st.op_info.update({"time": e.time, "season": e.season, "sun": e.sun.round(3).tolist()})


# ---------- terrain
def h_terrain3d(st, op, oid):
    name = op.get("name", "land"); cam_name = op.get("camera", "cam"); cam = _camera(st, cam_name); env = _env(st, cam_name); L = _layer(st, op)
    spec = {k: v for k, v in op.items() if k not in ("op", "camera", "layer", "id", "name", "cause", "entity", "role", "depends")}
    T = LS.Terrain(spec); ground = T.y(cam.eye[0], cam.eye[2])
    if "eye_clear" in spec:                                               # seat the land under the camera: the eye is this many metres above the ground beneath it
        spec["base"] = float(spec.get("base", 0)) + float(cam.eye[1]) - float(spec["eye_clear"]) - ground; T = LS.Terrain(spec); ground = T.y(cam.eye[0], cam.eye[2])
    if cam.projection != "orthographic" and cam.eye[1] < ground + .25: st.problem("LAND_EYE_UNDERGROUND", name, f"the camera eye (y {cam.eye[1]:.2f}) is at or under the ground here (y {ground:.2f})", 'raise the camera or add "eye_clear": 1.6 to terrain3d', "WARN")
    G, rows = LS.render_terrain(cam, T, env, spec, name)
    rid = _entity(st, name, "environment", {"type": "terrain", "camera": cam_name})
    for zone in ("near", "mid", "far"): _entity(st, f"{name}.{zone}", "object", {"plane": zone}, name)
    for r in rows:
        iid = f"{name}.{r['id']}"; it = _item(iid, r["pieces"], r["geom"], r["key"], cam_name, name, r.get("kind", "terrain"), r["reflect"], r["near"], {"zone": r["zone"], "cells": r["cells"]})
        _put(st, L, it); _link(st, f"{name}.{r['zone']}", iid, "base", rid)
    _land_sort(st, L)
    _record(st, cam_name, name, "terrain", spec=spec, items=[f"{name}.{r['id']}" for r in rows], level=T.level, far=G.far)
    st.op_info.update({"bands": len(rows), "pieces": sum(len(r["pieces"]) for r in rows), "far_m": round(G.far, 1), "cols": G.nc, "rows": G.nr})


# ---------- sky and clouds
def h_sky3d(st, op, oid):
    name = op.get("name", "sky"); cam_name = op.get("camera", "cam"); cam = _camera(st, cam_name); env = _env(st, cam_name); L = _layer(st, op)
    pieces, info = LS.draw_sky(cam, env, op, st.w, st.h); rid = _entity(st, name, "environment", {"type": "sky", "camera": cam_name})
    iid = f"{name}.dome"; _put(st, L, _item(iid, pieces, None, LS.SKY_KEY, cam_name, name, "sky", False)); _link(st, name, iid, "base", rid)
    _land_sort(st, L); _record(st, cam_name, name, "sky", horizon_y=info["horizon_y"], sun_xy=info["sun_xy"])
    st.op_info.update(info)


def h_cloud3d(st, op, oid):
    name = _named(op); cam_name, cam, env, _, _ = _ctx(st, op); L = _layer(st, op); n = int(op.get("count", 1)); seed = op.get("seed", 1); rs = np.random.default_rng(LS.seed_of(name, seed)); at0 = op.get("at", (0, 6000))
    rid = _entity(st, name, "environment", {"type": "clouds", "kind": op.get("kind", "cumulus"), "camera": cam_name}); recs = []
    spread = op.get("spread", (6000, 5000))
    for i in range(n):
        sub = dict(op); key = LS.CLOUD_KEY + 1000 - i
        if n > 1:
            sub["at"] = [float(at0[0] + rs.uniform(-.5, .5) * spread[0]), float(at0[1] + rs.uniform(0, 1) * spread[1])]
            sub["size"] = [float(op.get("size", (700, 240))[0] * rs.uniform(.55, 1.4)), float(op.get("size", (700, 240))[1] * rs.uniform(.6, 1.3))]
        pcs, info = LS.draw_cloud(cam, env, sub, LS.seed_of(name, seed, i)); cn = f"{name}.c{i}" if n > 1 else name
        if not pcs: continue
        if n > 1: _entity(st, cn, "object", {"type": "cloud"}, name)
        iid = f"{cn}.mass"; _put(st, L, _item(iid, pcs, info.get("sil"), key - float(info["d"]) * 1e-4, cam_name, name, "cloud", False, extra={"lit_dir": info["lit_dir"]}))
        _link(st, cn if n > 1 else name, iid, "base", rid); recs.append(iid)
    _land_sort(st, L); _record(st, cam_name, name, "clouds", items=recs); st.op_info.update({"clouds": len(recs)})


# ---------- water
def h_water3d(st, op, oid):
    name = op.get("name", "water"); cam_name, cam, env, T, trec = _ctx(st, op); L = _layer(st, op); level = float(op.get("level", T.level if T.level is not None else 0.0))
    G = _grid(cam, T, trec); seed = int(op.get("seed", 3)); rows, info = LS.render_water(cam, T, env, G, name, dict(op, level=level))
    if not rows:                                                          # not refused: a camera move can take a lake out of view, and a replay must survive that
        st.problem("LAND_WATER_EMPTY", name, f"no ground lies below water level {level} in this view", "give the terrain a basin or channel, raise the level, or turn the camera toward the water")
        _entity(st, name, "environment", {"type": "water", "camera": cam_name, "level": level}); _record(st, cam_name, name, "water", level=level, terrain=op.get("terrain", "land"), area=0.0, shore=[]); st.op_info.update({"area": 0.0}); return
    region = info["region"]; rid = _entity(st, name, "environment", {"type": "water", "camera": cam_name, "level": level})
    srow = rows[0]; base_id = f"{name}.surface"; _put(st, L, _item(base_id, srow["pieces"], region, LS.WATER_KEY, cam_name, name, "water", False, extra={"level": level})); _link(st, name, base_id, "base", rid)
    reflect = op.get("reflect", "all"); n_ref = 0; n_key = LS.WATER_KEY - 1
    if reflect is not False:
        items = sorted((it for it in list(L.items) if isinstance(it.get("spec"), dict) and it["spec"].get("land", {}).get("reflect") and it["spec"]["land"].get("camera") == cam_name), key=lambda it: -it["spec"]["land"]["key"])
        if isinstance(reflect, list): items = [it for it in items if it["spec"]["land"]["owner"] in reflect]
        chop = float(op.get("chop", .45)); total = 0; shapely.prepare(region)
        for it in items:
            ld = it["spec"]["land"]; r0 = float(ld.get("near", ld["key"]))
            pcs = sorted((p for p in it["pieces"] if p[0] is not None and not p[0].is_empty and p[2] > .7), key=lambda p: -p[0].area)
            if not pcs: continue
            geom = unary_union([p[0].simplify(.6) for p in pcs[:14]]); col = pcs[0][1]                 # a reflection is one calm mass per thing, broken by the ripples drawn over it
            try:
                g2 = LS.reflect_geom(cam, geom, max(r0, .5), level, wob=float(op.get("wobble", 2.4)) * (.5 + chop), wl=16.0, seed=seed).buffer(0)
            except Exception: continue
            out = []
            if not g2.is_empty and region.intersects(g2):
                g3 = g2.intersection(region)
                if not g3.is_empty and g3.area >= .4:
                    wc = LS.water_colour(env, cam, max(r0, .5), level); out.append((g3, LS.mix(col, wc, min(.88, .42 + .9 * chop)), 1.0))
            if not out: continue
            total += len(out); n_ref += 1; rid_item = f"{name}.refl.{it['id']}"; _put(st, L, _item(rid_item, out, None, n_key, cam_name, name, "reflection", False)); _link(st, name, rid_item, "detail", rid)
            n_key -= 1e-3
            if total > 2400: break
    marks = LS.ripple_marks(cam, env, G, region, level, op, seed) + LS.wave_marks(cam, T, env, G, region, level, op, seed)
    shore = LS.shoreline(cam, G, level)
    foam = LS.foam_marks(cam, T, env, shore, region, level, op, seed) + LS.glitter_marks(cam, env, region, level, seed)
    fid = f"{name}.surface_marks"; _put(st, L, _item(fid, marks, None, n_key - 1, cam_name, name, "water_marks", False)); _link(st, name, fid, "detail", rid)
    fid2 = f"{name}.foam"; _put(st, L, _item(fid2, foam, None, n_key - 2, cam_name, name, "water_marks", False)); _link(st, name, fid2, "detail", rid)
    _land_sort(st, L)
    _record(st, cam_name, name, "water", level=level, terrain=op.get("terrain", "land"), area=float(region.area), shore=[np.round(c, 3).tolist() for c in shore[:6]])
    st.op_info.update({"reflected_items": n_ref, "marks": len(marks), "foam": len(foam), "area": round(region.area, 1), "shores": len(shore)})


# ---------- paths and cliffs
def _clear_tufts(st, L, cam_name, strip):
    """grass does not grow on a trodden path: drop the terrain tufts rooted inside the strip"""
    if strip is None or strip.is_empty: return
    shapely.prepare(strip); n = 0
    for it in list(L.items):
        ld = it.get("spec", {}).get("land") if isinstance(it.get("spec"), dict) else None
        if not ld or ld.get("kind") != "tufts" or ld.get("camera") != cam_name or not it["pieces"]: continue
        gs = np.array([p[0] for p in it["pieces"]], dtype=object); b = shapely.bounds(gs); cx = (b[:, 0] + b[:, 2]) / 2; root = b[:, 3] - .4
        hit = shapely.contains_xy(strip, cx, root)
        if hit.any():
            n += int(hit.sum()); it2 = dict(it); it2["pieces"] = [p for p, h_ in zip(it["pieces"], hit) if not h_]; _put(st, L, it2)
    st.op_info["cleared_tufts"] = n


def h_path3d(st, op, oid):
    name = _named(op); cam_name, cam, env, T, trec = _ctx(st, op); L = _layer(st, op)
    if not isinstance(op.get("points"), list) or len(op["points"]) < 2: raise BadOp("path3d needs points", '{"op": "path3d", "name": "trail", "points": [[0,2],[3,20],[-2,50]], "w": 2}')
    G = _grid(cam, T, trec); rows, info = LS.render_path(cam, T, env, G, name, op); rid = _entity(st, name, "environment", {"type": "path", "camera": cam_name, "width_m": float(op.get("w", 2.0))})
    for r in rows:
        iid = f"{name}.{r['id']}"; _put(st, L, _item(iid, r["pieces"], r["geom"], r["key"], cam_name, name, "path", False, r["near"])); _link(st, name, iid, "base", rid)
    _clear_tufts(st, L, cam_name, unary_union([r["geom"] for r in rows if r.get("geom") is not None]) if rows else None)
    _land_sort(st, L); _record(st, cam_name, name, "path", center=info["center"], w=float(op.get("w", 2.0)), items=[f"{name}.{r['id']}" for r in rows])
    st.op_info.update({"segments": len(rows)})


def h_cliff3d(st, op, oid):
    name = _named(op); cam_name, cam, env, T, trec = _ctx(st, op); L = _layer(st, op); cl = T.s.get("cliffs") or []; idx = int(op.get("index", 0))
    if idx >= len(cl): raise BadOp(f"cliff3d: terrain '{op.get('terrain','land')}' has no cliff {idx}", "add it to terrain3d.cliffs")
    seed = int(op.get("seed", 1)); mesh = LS.cliff_mesh(T, cl[idx]["line"], dict(cl[idx], strata=int(op.get("strata", cl[idx].get("strata", 6)))), seed)
    rows = LS.draw_cliff(cam, env, mesh, name, seed, op, T); rid = _entity(st, name, "environment", {"type": "cliff", "camera": cam_name})
    for r in rows:
        iid = f"{name}.{r['id']}"; _put(st, L, _item(iid, r["pieces"], r["geom"], r["key"], cam_name, name, "cliff", True, r["near"])); _link(st, name, iid, "base", rid)
    n_t = int(op.get("talus", 12)); rs = np.random.default_rng(LS.seed_of(name, seed, "talus")); pts = mesh["pts"]; nc = pts.shape[0]; talus = []
    for i in range(n_t):                                                  # blocks that fell from the wall: at the foot, scaled to what the wall could drop (estimated)
        c = int(rs.integers(0, nc)); xz = pts[c, -1, [0, 2]] + mesh["nout"][c] * float(rs.uniform(.3, 4.5)); y = T.y(xz[0], xz[1]); s = float(rs.uniform(.5, 2.2))
        if T.level is not None and y < T.level - .3: continue
        blocks, planes = LS.rock_blocks((s * 1.3, s * .8, s), int(rs.integers(0, 1 << 30)), 0, bedding=8, joint=30, fracture=0)
        pc, info = LS.draw_rock(cam, T, env, blocks, planes, [xz[0], y - s * .1, xz[1]], float(rs.uniform(0, 360)), LS.seed_of(name, i), moss=.0)
        if not pc: continue
        tid = f"{name}.talus{i}"; _put(st, L, _item(tid, pc, info["sil"], float(info["d"]), cam_name, name, "rock", True)); _link(st, name, tid, "detail", rid); talus.append(tid)
    _land_sort(st, L); _record(st, cam_name, name, "cliff", index=idx, strata=mesh["bands"], items=[f"{name}.{r['id']}" for r in rows] + talus, top=np.round(pts[::6, 0], 3).tolist(), foot=np.round(pts[::6, -1], 3).tolist())
    st.op_info.update({"chunks": len(rows), "talus": len(talus), "strata": len(mesh["bands"])})


# ---------- rocks and plants
def _shadow_item(st, L, op, cam, cam_name, env, T, name, at, rx, h_m, key, width=None, opacity=None):
    if T is None: return None
    poly = LS.cast_ellipse(cam, T, env, (at[0], at[2]), rx, h_m, width=width); g = LS.drape_poly(cam, T, poly, lift=.015)
    if g is None or g.is_empty: return None
    op_ = (float(op.get("shadow_opacity", .2)) if opacity is None else opacity) * (.5 if env.time == "overcast" else 1)
    iid = f"{name}.shadow"; it = _item(iid, [(g, env.grade(env.T["shadow_col"]), op_)], g, key + 1e-4, cam_name, name, "shadow", False)
    _put(st, L, it); return iid


def _draw_rock_op(st, op, L, cam_name, cam, env, T, name, at, rid, variant=None):
    size = op.get("size", (3.0, 1.6, 2.2)); rot = float(op.get("rot", 0)); seed = int(op.get("seed", 1)); h_size = float(size[1])
    v = int(op.get("variant", 0)) if variant is None else variant
    blocks, planes = LS.rock_blocks(tuple(float(x) for x in size), seed, v, float(op.get("bedding", 8)), float(op.get("joint", 30)), int(op.get("fracture", 1)))
    sink = float(op.get("sink", .15)) * h_size; base = np.array([at[0], at[1] - sink, at[2]], float)
    pc, info = LS.draw_rock(cam, T, env, blocks, planes, base, rot, LS.seed_of(name), moss=float(op.get("moss", .5)), tone_shift=float(op.get("tone", 0)))
    if not pc: return None
    key = float(info["d"]); shid = _shadow_item(st, L, op, cam, cam_name, env, T, name, base, float(size[0]) * .6, h_size * .9, key, width=float(size[2]) * .65)
    iid = f"{name}.body"; _put(st, L, _item(iid, pc, info["sil"], key, cam_name, name, "rock", True, extra={"planes": {k: np.round(v_, 4).tolist() for k, v_ in planes.items()}, "base": np.round(base, 3).tolist()})); _link(st, name, iid, "base", rid)
    if shid: SC.add_link(st, name, shid, "cast", name, rid)
    return iid


def h_rock3d(st, op, oid):
    name = _named(op); cam_name, cam, env, T, trec = _ctx(st, op); L = _layer(st, op); at = _ground(T, op.get("at", (0, 0)))
    rid = _entity(st, name, "environment", {"type": "rock", "camera": cam_name, "seed": op.get("seed", 1)})
    iid = _draw_rock_op(st, op, L, cam_name, cam, env, T, name, at, rid); _land_sort(st, L); _record(st, cam_name, name, "rock", at=np.round(at, 3).tolist(), items=[iid] if iid else [])
    st.op_info.update({"rock": iid, "at": np.round(at, 2).tolist()})


def _tree(st, op, L, cam_name, cam, env, T, name, at, species, H, seed, variant, rid, rot=None, lod=None, tone=None):
    if species not in LS.SPECIES: raise BadOp(f"unknown species '{species}'", ", ".join(LS.SPECIES))
    K = LS.tree_skeleton(species, H, seed, variant, leafless=env.S["leafless"]); r = float(op.get("rot", LS.seed_of(name) % 360)) if rot is None else float(rot)
    if lod is None: lod = op.get("lod", "auto")
    parts, info = LS.draw_tree(cam, T, env, K, at, r, lod, tone_shift=float(op.get("tone", 0)) if tone is None else float(tone), aerial=op.get("aerial", True))
    key = float(info["d"]); it_ids = []
    if T is not None and info["lod"] <= 2:                                # a far tree gets a small contact shadow only: cast shadows at that distance read as a stain, not a form
        crown = K.crown_r or (H * .3); far = info["lod"] == 2; shid = _shadow_item(st, L, op, cam, cam_name, env, T, name, at, crown * (.45 if far else .7), H * (.22 if far else .82), key, width=crown * (.5 if far else .75), opacity=.2 if far else None)
        if shid: it_ids.append(shid); SC.add_link(st, name, shid, "cast", name, rid)
    for part in ("back", "roots", "trunk", "front"):
        if not parts[part]: continue
        iid = f"{name}.{part}"; geom = info["sil"] if part == "front" else None
        _put(st, L, _item(iid, parts[part], geom, key, cam_name, name, "tree", part in ("back", "front", "trunk"), extra={"species": species, "lod": info["lod"], "at": np.round(at, 3).tolist(), "H": H, "px": round(info["px"], 2), "structure": K.structure, "stamp": f"{species}:{seed}:{variant}:{round(r, 1)}"}))
        ent = f"{name}.{'foliage' if part in ('back', 'front') else part}"
        if ent not in st.entities: _entity(st, ent, "object", {"part": part}, name)
        _link(st, ent, iid, "base", rid); it_ids.append(iid)
    return it_ids, info, K


def h_tree3d(st, op, oid):
    name = _named(op); cam_name, cam, env, T, trec = _ctx(st, op); L = _layer(st, op); at = _ground(T, op.get("at", (0, 0))); H = float(op.get("h", 16)); species = op.get("species", "oak")
    rid = _entity(st, name, "environment", {"type": "tree", "species": species, "camera": cam_name, "seed": op.get("seed", 1), "variant": op.get("variant", 0)})
    ids, info, K = _tree(st, op, L, cam_name, cam, env, T, name, at, species, H, int(op.get("seed", 1)), int(op.get("variant", 0)), rid)
    _land_sort(st, L); _record(st, cam_name, name, "tree", at=np.round(at, 3).tolist(), species=species, H=H, items=ids, lod=info["lod"], pieces=info["pieces"], main=K.main_count, clusters=len(K.clusters), base_xy=info["base_xy"])
    st.op_info.update({"species": species, "lod": info["lod"], "px": round(info["px"], 1), "pieces": info["pieces"], "main": K.main_count, "clusters": len(K.clusters), "segs": len(K.segs)})


def h_plant3d(st, op, oid):
    name = _named(op); cam_name, cam, env, T, trec = _ctx(st, op); L = _layer(st, op); species = op.get("species", "grass"); count = int(op.get("count", 1)); spread = float(op.get("spread", 2.0)); at0 = op.get("at", (0, 0)); h0 = float(op.get("h", .7)); seed = int(op.get("seed", 1))
    if species not in LS.PLANT_SPECIES: raise BadOp(f"unknown plant species '{species}'", ", ".join(LS.PLANT_SPECIES))
    rid = _entity(st, name, "environment", {"type": "plant", "species": species, "camera": cam_name}); rs = np.random.default_rng(LS.seed_of(name, seed)); ids = []
    at0 = _ground(T, at0)
    for i in range(count):
        ang = rs.uniform(0, LS.TAU); dist = spread * math.sqrt(rs.uniform(0, 1)) if count > 1 else 0; x = at0[0] + math.cos(ang) * dist; z = at0[2] + math.sin(ang) * dist
        xz = (x, z); pc, info = LS.plant_marks(cam, T, env, species, xz, h0 * rs.uniform(.75, 1.2), LS.seed_of(name, seed, i), float(op.get("tone", 0)))
        iid = f"{name}.p{i}" if count > 1 else f"{name}.body"; d = float(LS.depth_key(cam, x, z)); _put(st, L, _item(iid, pc, None, d, cam_name, name, "plant", True, extra={"species": species})); ids.append(iid); _link(st, name, iid, "base", rid)
    _land_sort(st, L); _record(st, cam_name, name, "plant", at=np.round(at0, 3).tolist(), species=species, count=count, items=ids)
    st.op_info.update({"plants": count, "species": species})


def _place_scatter(T, op, cam, st, cam_name):
    region = op.get("region"); spacing = float(op.get("spacing", 6.0)); count = int(op.get("count", 30)); seed = int(op.get("seed", 1)); rs = np.random.default_rng(LS.seed_of("scatter", op.get("name"), seed))
    if not region or len(region) < 3: raise BadOp("scatter3d needs a region polygon", '"region": [[x, z], ...]')
    poly = Polygon(region).buffer(0); minx, minz, maxx, maxz = poly.bounds; avoid = []
    for nm in op.get("avoid", ()) or ():
        r = st.rulers.get(f"land:{cam_name}:{nm}")
        if r is None: raise BadOp(f"scatter3d: nothing named '{nm}' to avoid", "name a path3d, site3d or water body")
        if r["type"] == "path":
            P = np.asarray(r["center"], float); avoid.append(shapely.LineString(P).buffer(float(r.get("w", 2)) * .9))
        elif r["type"] == "site":
            avoid.append(Point(r["at"][0], r["at"][2]).buffer(max(float(r.get("w", 8)), float(r.get("d", 6))) * .75))
    avu = unary_union(avoid) if avoid else None; pts = []; attempts = 0; cl = float(op.get("cluster", .25)); seedn = LS.seed_of("cl", seed)
    while len(pts) < count and attempts < count * 200:
        attempts += 1; x, z = rs.uniform(minx, maxx), rs.uniform(minz, maxz)
        if not poly.contains(Point(x, z)): continue
        if cl and float(LS.fbm(np.array([x]), np.array([z]), spacing * 9, seedn, 2)[0]) < -cl: continue
        if avu is not None and avu.contains(Point(x, z)): continue
        y = T.y(x, z)
        if T.level is not None and y < T.level + .4: continue
        if float(T.normal(np.array([x]), np.array([z]))[0, 1]) < .72: continue
        if any((x - a) ** 2 + (z - b) ** 2 < spacing * spacing for a, b in pts): continue
        pts.append((x, z))
    return pts, rs


def h_scatter3d(st, op, oid):
    name = _named(op); cam_name, cam, env, T, trec = _ctx(st, op); L = _layer(st, op); kind = op.get("kind", "tree"); species = op.get("species", {"oak": 1})
    names = list(species); w = np.array([species[n] for n in names], float); w = w / w.sum(); h = op.get("h", (10, 18)); seed = int(op.get("seed", 1)); family = bool(op.get("family"))
    pts, rs = _place_scatter(T, op, cam, st, cam_name); rid = _entity(st, name, "group", {"type": "scatter", "kind": kind, "camera": cam_name}); ids = []; n_ind = 0; lods = {}
    pts = sorted(pts, key=lambda p: -float(LS.depth_key(cam, p[0], p[1])))
    if pts:                                                               # instances outside the view cost marks nobody can see; a whole-frame margin keeps crowns that lean into it
        arr = np.array([[x, T.y(x, z), z] for x, z in pts]); visible = (cam.to_cam(arr)[:, 2] > cam.near + .5) if cam.projection != "orthographic" else np.ones(len(arr), bool); xy_ = cam.project(arr)
        visible &= (xy_[:, 0] > -st.w * .5) & (xy_[:, 0] < st.w * 1.5) & (xy_[:, 1] < st.h * 1.8)
        pts = [p for p, v in zip(pts, visible) if v]
    for i, (x, z) in enumerate(pts):
        sp = names[int(rs.choice(len(names), p=w))]; H = float(rs.uniform(h[0], h[1])); at = np.array([x, T.y(x, z), z], float); inst = f"{name}.i{i}"
        ind_seed = seed if family else LS.seed_of(name, seed, i) % (1 << 30)
        _entity(st, inst, "environment", {"type": kind, "species": sp, "seed": ind_seed, "variant": i}, name)
        if kind == "tree":
            sub, info, K = _tree(st, op, L, cam_name, cam, env, T, inst, at, sp, H, ind_seed, i, rid); lods[info["lod"]] = lods.get(info["lod"], 0) + 1
        elif kind == "rock":
            s = H; v = dict(op, size=[s, s * .55, s * .8], seed=ind_seed, variant=i); iid = _draw_rock_op(st, v, L, cam_name, cam, env, T, inst, at, rid); sub = [iid] if iid else []
        elif kind == "plant":
            pc, info = LS.plant_marks(cam, T, env, sp, (x, z), H, ind_seed, float(op.get("tone", 0))); iid = f"{inst}.body"; _put(st, L, _item(iid, pc, None, float(LS.depth_key(cam, x, z)), cam_name, name, "plant", True, extra={"species": sp})); _link(st, inst, iid, "base", rid); sub = [iid]
        else: raise BadOp(f"unknown scatter kind '{kind}'", "tree, rock, plant")
        ids += sub; n_ind += 1
    _land_sort(st, L); _record(st, cam_name, name, "scatter", item_kind=kind, n=n_ind, items=ids, lods=lods, pts=[[round(a, 2), round(b, 2)] for a, b in pts])
    st.op_info.update({"placed": n_ind, "lods": lods})


# ---------- buildings in the terrain (reuses building3d)
BUILD_KEYS = ("w", "d", "h", "bays", "front", "left", "right", "back", "roof", "chimney", "steps", "wall_material", "wall_pattern", "thick", "wear", "weight", "hand", "mode", "lod", "parts")


def h_site3d(st, op, oid):
    import ops as OPS
    name = _named(op); cam_name, cam, env, T, trec = _ctx(st, op); L = _layer(st, op); at = op.get("at", (0, 0)); x, z = float(at[0]), float(at[1]); rot = float(op.get("rot", 0)); w, d = float(op.get("w", 8)), float(op.get("d", 6))
    if not isinstance(op.get("h"), (int, float)): raise BadOp("site3d needs w, d, h", '{"op": "site3d", "name": "house", "at": [10, 40], "w": 8, "d": 6, "h": 3, "bays": {"n": 3, "door": 1}, "roof": {"pitch": 40}}')
    R = PS.rot_y(rot); co = np.array([[-w / 2, 0, 0], [w / 2, 0, 0], [w / 2, 0, d], [-w / 2, 0, d]]) @ R.T + np.array([x, 0, z]); g_y = T.height(co[:, 0], co[:, 2]); y0 = float(np.mean(g_y)); dmean = float(LS.depth_key(cam, x, z))
    key = float(np.min(LS.depth_key(cam, co[:, 0], co[:, 2])))
    apron = float(op.get("apron", 1.8))
    if apron > 0:
        foot = Polygon(co[:, [0, 2]]).buffer(apron * .9, join_style=1); rs = np.random.default_rng(LS.seed_of(name, "apron")); pts = np.asarray(foot.exterior.coords)[:-1]; 
        pts = pts + rs.normal(0, apron * .28, pts.shape)
        ag = LS.drape_poly(cam, T, Polygon(pts).buffer(0), lift=.03)
        if ag is not None and not ag.is_empty:
            _put(st, L, _item(f"{name}.apron", [(ag, env.col("dirt", -.1, dmean), 1.0)], ag, key + .05, cam_name, name, "apron", False))
    cols = {m: env.col(c, 0.0, dmean) for m, c in dict(LS.MATERIALS, brick="#9a4f3c", shingle="#5a4a48", glass="#7fa5a5", glassdark="#27343c", iron="#3d3a3c").items()}
    for m, c in (op.get("materials") or {}).items(): cols[m] = env.col(c, 0.0, dmean)
    b = {k: v for k, v in op.items() if k in BUILD_KEYS}
    b.update(op="building3d", camera=cam_name, name=name, at=[x, y0, z], rot=rot, layer=L.name, colors=cols, light3d=[float(v) for v in env.sun])
    if "wall_material" not in b: b["wall_material"] = "plaster"
    OPS.HANDLERS["building3d"](st, b, oid)
    rec = st.rulers[f"solid:{cam_name}:{name}"]; low = float(np.min(g_y)); ph = y0 - low + .7                     # plinth: from the floor down below the lowest ground; nearer terrain bands hide whatever is under the soil
    cname = f"{name}_plinthC"; OPS.HANDLERS["component3d"](st, {"name": cname, "parts": [{"id": "body", "prim": "box", "w": w + .24, "h": ph, "d": d + .24, "at": [0, 0, d / 2], "material": "stone", "patterns": {"front": {"kind": "courses", "spacing": .55, "height": .34}}}]}, oid)
    plinth = {"op": "prop3d", "camera": cam_name, "name": f"{name}_plinth", "component": cname, "at": [x, y0 - ph, z], "rot": rot, "colors": cols, "layer": L.name, "shadow": False, "float": True, "light3d": [float(v) for v in env.sun]}
    OPS.HANDLERS["prop3d"](st, plinth, oid)
    prec = st.rulers[f"solid:{cam_name}:{name}_plinth"]; rid = SC.current_op(st)
    for iid in prec["items"]:
        _, it = st.find_item(iid); it["spec"]["land"] = {"camera": cam_name, "key": key + .03, "owner": name, "kind": "plinth", "reflect": True, "near": key}
    for iid in rec["items"]:
        _, it = st.find_item(iid); it["spec"]["land"] = {"camera": cam_name, "key": key, "owner": name, "kind": "building", "reflect": True, "near": key}
    # the building's own shadow on the ground, cast by the sun, draped over the slope
    foot_xz = Polygon(co[:, [0, 2]]); sun = env.sun; sl = (float(op["h"]) + d * .4) / max(sun[1], .18); dirxz = -PS.unit([sun[0], sun[2]]) * sl * .55
    sh = unary_union([foot_xz, shapely.affinity.translate(foot_xz, dirxz[0], dirxz[1])]).convex_hull
    g = LS.drape_poly(cam, T, sh, lift=.01)
    if g is not None and not g.is_empty:
        sid = f"{name}.cast"; _put(st, L, _item(sid, [(g, env.grade(env.T["shadow_col"]), .38 if env.time != "overcast" else .2)], g, key + .02, cam_name, name, "shadow", False))
    door_local = np.array([0.0, 0.0, -.3])
    bays = op.get("bays")
    if bays:
        n = int(bays["n"]); door_bay = int(bays.get("door", n // 2)); door_local[0] = -w / 2 + w / n * (door_bay + .5)
    door = door_local @ R.T + np.array([x, y0, z]); st.anchors[f"site.{name}.door"] = tuple(float(v) for v in cam.project(door[None])[0])
    glow = op.get("glow", env.time in ("night", "evening"))
    glows = []
    if glow and bays:
        n = int(bays["n"]); bw = w / n
        for i in range(n):
            if i == int(bays.get("door", n // 2)): continue
            cx = -w / 2 + bw * (i + .5); ww = min(bw * .5, 1.15) * .78; hh = 1.35 * .84; sill = .95 + .1
            q = np.array([[cx - ww / 2, sill, -.02], [cx + ww / 2, sill, -.02], [cx + ww / 2, sill + hh, -.02], [cx - ww / 2, sill + hh, -.02]]) @ R.T + np.array([x, y0, z])
            pr = cam.project_ring(q); g_ = PS._poly(pr) if pr is not None else None
            if g_ is not None: glows.append((g_, "#ffcf7e", 1.0)); glows.append((g_.buffer(4, quad_segs=3), "#ffb04e", .28))
    if glows:
        gid = f"{name}.glow"; _put(st, L, _item(gid, glows, None, key - .01, cam_name, name, "glow", True))
    _entity(st, name, "environment", {"type": "site", "camera": cam_name, "ground_y": y0, "footprint": co[:, [0, 2]].round(2).tolist()})
    _land_sort(st, L)
    _record(st, cam_name, name, "site", at=[x, y0, z], w=w, d=d, h=float(op["h"]), rot=rot, ground=g_y.round(3).tolist(), items=list(rec["items"]) + list(prec["items"]), door=door.round(3).tolist(), plinth=ph)
    st.op_info.update({"ground_y": round(y0, 2), "plinth_m": round(ph, 2), "door": st.anchors[f"site.{name}.door"]})


# ---------- foreground framing
def h_frame3d(st, op, oid):
    name = _named(op); cam_name, cam, env, _, _ = _ctx(st, op); L = _layer(st, op); pc = LS.frame_marks(cam, env, op, LS.seed_of(name, op.get("seed", 1)))
    rid = _entity(st, name, "environment", {"type": "framing", "kind": op.get("kind", "bough"), "camera": cam_name}); key = float(op.get("depth", 1.0))
    geom = unary_union([g for g, _, _ in pc]) if pc else None
    iid = f"{name}.body"; _put(st, L, _item(iid, pc, geom, key, cam_name, name, "frame", False, extra={"frame_kind": op.get("kind", "bough")})); _link(st, name, iid, "base", rid)
    _land_sort(st, L); _record(st, cam_name, name, "frame", frame_kind=op.get("kind", "bough"), items=[iid], depth=key)
    st.op_info.update({"pieces": len(pc)})


# ---------- story-led details
def _detail_world(where, T, st, cam_name, op, cam, i, rs):
    """a concrete (x, y, z) for a detail, on a real structure of the scene: the path edge, the site, the shore"""
    path = st.rulers.get(f"land:{cam_name}:{op.get('path')}") if op.get("path") else None; site = st.rulers.get(f"land:{cam_name}:{op.get('site')}") if op.get("site") else None; water = st.rulers.get(f"land:{cam_name}:{op.get('water')}") if op.get("water") else None
    def along(t, off):
        C = np.asarray(path["center"], float); k = int(t * (len(C) - 1)); k1 = min(k + 1, len(C) - 1); dd = PS.unit(C[k1] - C[k] if k1 != k else C[k] - C[k - 1]); n = np.array([dd[1], -dd[0]]); p = C[k] + n * off
        return np.array([p[0], T.y(p[0], p[1]), p[1]], float)
    if where in ("path_edge", "path_fork", "on_path") and path:
        side = 1 if rs.uniform() > .5 else -1; w = path.get("w", 2.0); t = {"path_edge": .22 + .25 * (i % 3) / 2, "path_fork": .45, "on_path": .3}[where]
        return along(t, 0 if where == "on_path" else side * w * 1.3), "path:" + op.get("path")
    if where in ("near_site", "site_door", "site") and site:
        at = np.asarray(site["at"], float); yaw = math.radians(site.get("rot", 0)); ca, sa = math.cos(yaw), math.sin(yaw); d, w = site["d"], site["w"]
        if where == "site_door":
            door = np.asarray(site["door"], float); return np.array([door[0] + .9, door[1], door[2] - .25]), "door:" + op.get("site")
        if where == "site":
            q = at + np.array([ca * w * .25 + sa * d * .35, site["h"] + d * .55, -sa * w * .25 + ca * d * .35]); return q, "chimney:" + op.get("site")
        side = 1 if rs.uniform() > .5 else -1; q = at + np.array([ca * side * (w * .5 + 2.6), 0, -sa * side * (w * .5 + 2.6) - 2.5]); q[1] = T.y(q[0], q[2]); return q, "beside:" + op.get("site")
    if where == "shore" and water and water.get("shore"):
        cnt = np.asarray(water["shore"][0], float); xy = cam.project(cnt); mid = np.argmin(np.abs(xy[:, 0] - cam.W * (.42 + .16 * ((i % 3) / 2 - .5)))); q = cnt[mid].copy(); land = np.array([0.0, 0.0, -2.5]); q = q + land; q[1] = max(T.y(q[0], q[2]), (T.level or 0)); return q, "shore:" + op.get("water")
    if where == "skyline":
        x0, z0 = float(cam.eye[0]) + rs.uniform(-40, 60), float(cam.eye[2]) + rs.uniform(60, 180); return np.array([x0, T.y(x0, z0), z0]), "skyline"
    if where == "sky_low":
        return None, "sky"
    return None, None


def _mat_colours(env, d):
    return {m: env.col(c, 0.0, d) for m, c in dict(LS.MATERIALS, brick="#9a4f3c", shingle="#5a4a48").items()}


def h_story3d(st, op, oid):
    import ops as OPS
    name = op.get("name", "details"); cam_name, cam, env, T, trec = _ctx(st, op); L = _layer(st, op); brief = op.get("brief", ""); limit = int(op.get("limit", 4)); seed = int(op.get("seed", 1)); rs = np.random.default_rng(LS.seed_of(name, seed)); picks = LS.choose_details(brief, limit)
    rid = _entity(st, name, "group", {"type": "story", "brief": brief, "camera": cam_name}); placed = []
    for i, dt in enumerate(picks):
        kind = dt["kind"]; dn = f"{name}.{kind}{i}"; at, anchored = _detail_world(dt["where"], T, st, cam_name, op, cam, i, rs); reason = dt["reason"]
        if at is None and dt["where"] != "sky_low": continue
        d = float(LS.depth_key(cam, at[0], at[2])) if at is not None else 300.0
        _entity(st, dn, "object", {"type": "detail", "kind": kind, "reason": reason, "where": dt["where"], "anchored": anchored, "brief": brief}, name)
        if kind in LS.DETAIL_PARTS:
            cname = f"detail_{kind}"
            if not st.rulers.get(f"component:{cname}"): OPS.HANDLERS["component3d"](st, {"name": cname, "parts": LS.DETAIL_PARTS[kind]}, oid)
            colors = dict(_mat_colours(env, d)); rot = float(rs.uniform(-25, 25)) if kind != "fence" else float(rs.uniform(-8, 8))
            OPS.HANDLERS["prop3d"](st, {"op": "prop3d", "camera": cam_name, "name": dn.replace(".", "_"), "component": cname, "at": [float(at[0]), float(at[1]), float(at[2])], "rot": rot, "colors": colors, "layer": L.name, "light3d": [float(v) for v in env.sun], "shadow": True}, oid)
            prec = st.rulers[f"solid:{cam_name}:{dn.replace('.', '_')}"]
            for iid in prec["items"]:
                _, it = st.find_item(iid); it["spec"]["land"] = {"camera": cam_name, "key": d, "owner": name, "kind": "detail", "reflect": True, "near": d}; _link(st, dn, iid, "base", rid)
            placed.append({"kind": kind, "reason": reason, "where": anchored, "items": list(prec["items"])})
        elif kind == "lantern":
            OPS.HANDLERS["prop3d"](st, {"op": "prop3d", "camera": cam_name, "name": dn.replace(".", "_"), "type": "lantern", "at": [float(at[0]), float(at[1]) + 0, float(at[2])], "layer": L.name, "light3d": [float(v) for v in env.sun], "colors": _mat_colours(env, d), "shadow": False}, oid)
            prec = st.rulers[f"solid:{cam_name}:{dn.replace('.', '_')}"]
            for iid in prec["items"]:
                _, it = st.find_item(iid); it["spec"]["land"] = {"camera": cam_name, "key": d - .02, "owner": name, "kind": "detail", "reflect": False, "near": d}; _link(st, dn, iid, "base", rid)
            placed.append({"kind": kind, "reason": reason, "where": anchored, "items": list(prec["items"])})
        elif kind == "cairn":
            ids = []; y = float(at[1]); sizes = [1.0, .72, .5, .32]
            for k, s in enumerate(sizes):
                blocks, planes = LS.rock_blocks((s * .9, s * .55, s * .8), LS.seed_of(dn, k) % 9999, 0, fracture=0); pc, info = LS.draw_rock(cam, T, env, blocks, planes, [at[0] + rs.uniform(-.05, .05), y, at[2] + rs.uniform(-.05, .05)], float(rs.uniform(0, 360)), LS.seed_of(dn, k), moss=.2); y += s * .42
                iid = f"{dn}.s{k}"; _put(st, L, _item(iid, pc, info["sil"], d - k * 1e-3, cam_name, name, "detail", True)); _link(st, dn, iid, "base", rid); ids.append(iid)
            placed.append({"kind": kind, "reason": reason, "where": anchored, "items": ids})
        elif kind == "weeds":
            ids = []
            for k in range(int(op.get("weed_count", 7))):
                x, z = at[0] + rs.uniform(-.7, .7), at[2] + rs.uniform(-3, 3); pc, _ = LS.plant_marks(cam, T, env, "grass", (x, z), .55, LS.seed_of(dn, k)); iid = f"{dn}.w{k}"; _put(st, L, _item(iid, pc, None, float(LS.depth_key(cam, x, z)), cam_name, name, "detail", False)); _link(st, dn, iid, "base", rid); ids.append(iid)
            placed.append({"kind": kind, "reason": reason, "where": anchored, "items": ids})
        elif kind == "smoke":
            ids = []; base = np.asarray(at, float); pcs = []; b = np.random.default_rng(LS.seed_of(dn, "smoke")); drift = PS.unit([.5, 0, .2]) * (2 + d * .01); col = LS.mix(env.T["cloud_shade"], env.T["cloud_lit"], .4)
            for k in range(14):
                t = k / 14; P = base + np.array([0, 2.0 + 13 * t, 0]) + drift * (t ** 1.4) * 5 + b.normal(0, .4, 3); xy = cam.project(P[None])[0]; sc = cam.scale_at(P); r = sc * (.45 + 1.7 * t)
                pcs.append((LS.blob(xy[0], xy[1], r, r * .9, b, 7, .14, 20), col, max(.08, .5 - t * .42)))
            iid = f"{dn}.puffs"; _put(st, L, _item(iid, pcs, None, d - .05, cam_name, name, "detail", False)); _link(st, dn, iid, "base", rid); placed.append({"kind": kind, "reason": reason, "where": anchored, "items": [iid]})
        elif kind == "crow":
            pcs = []; b = np.random.default_rng(LS.seed_of(dn))
            hy = cam.horizon_y() or st.h * .6
            for k in range(int(op.get("crows", 4))):
                x = b.uniform(.15, .8) * st.w; y = hy - b.uniform(.08, .32) * st.h; s = b.uniform(3.5, 8.5) * (st.w / 1200)
                pcs.append((LS.taper_strip(np.array([[x - s, y - s * .4], [x - s * .35, y - s * .05], [x, y], [x + s * .35, y - s * .05], [x + s, y - s * .35]]), s * .13, s * .05), env.grade("#201c28"), 1.0))
            iid = f"{dn}.flock"; _put(st, L, _item(iid, pcs, None, 800.0, cam_name, name, "detail", False)); _link(st, dn, iid, "base", rid); placed.append({"kind": kind, "reason": reason, "where": "sky", "items": [iid]})
        elif kind == "dead_tree":
            ids, info, _K = _tree(st, op, L, cam_name, cam, env, T, dn, np.asarray(at, float), "dead", float(rs.uniform(9, 13)), LS.seed_of(dn) % 9999, 0, rid); placed.append({"kind": kind, "reason": reason, "where": anchored, "items": ids})
    _land_sort(st, L); _record(st, cam_name, name, "story", brief=brief, details=placed)
    st.op_info.update({"details": [{"kind": p["kind"], "reason": p["reason"]} for p in placed]})


HANDLERS = {"land_env": h_land_env, "terrain3d": h_terrain3d, "sky3d": h_sky3d, "cloud3d": h_cloud3d, "water3d": h_water3d, "path3d": h_path3d, "cliff3d": h_cliff3d, "rock3d": h_rock3d,
            "tree3d": h_tree3d, "plant3d": h_plant3d, "scatter3d": h_scatter3d, "site3d": h_site3d, "frame3d": h_frame3d, "story3d": h_story3d}
