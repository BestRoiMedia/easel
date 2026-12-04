#!/usr/bin/env python3
"""Phase 20, materials and edges: every material on real forms, roughness and surface-oriented highlights, transparency, reflections clipped by the receiver, satin following folds,
metal planes, texture scale, simplification levels, a material swap that leaves construction and light alone, edge roles and modes, independent fill and ink, focal and depth,
omission defended, detail budgets, crispness protected in clean styles. Planted defects included; none of this proves the pictures are good."""
import copy, hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, scratch  # noqa: E402
import numpy as np  # noqa: E402
import core, depend as DEP, ops as OPS, render as R, scene as SC, materials as MT  # noqa: E402
from core import BadOp, Doc  # noqa: E402

C = Cases("easel.test_materials")
TD = scratch("easel_materials_")
n = [0]
PAL = {"ink": "#1d1520", "bg": "#8d8a86", "skin": "#e8c4a8", "hair": "#7b3f2a", "fabric": "#5a6f99", "satin": "#8d3650", "leather": "#6e4a2c", "metal": "#9aa2ad", "gold": "#c99a3f",
       "wood": "#9b6b3f", "stone": "#8c8982", "glass": "#c9dde0", "ceramic": "#e4e0d2", "water": "#4a7c8c", "dark": "#2f3a55", "red": "#c0533f", "white": "#efe9dc"}
BASE = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "scene", "kind": "vector"}, {"op": "layer", "name": "ink", "kind": "vector"}, {"op": "layer", "name": "folds", "kind": "vector", "export": False}]
KEY = {"op": "light_guide", "id": "key", "as": "key", "dir": [-0.55, -0.75, 0.6]}
MATNAMES = ("skin", "hair", "fabric", "satin", "leather", "metal", "gold", "wood", "stone", "glass", "ceramic", "water")


def mk(ops, w=300, h=300, ppu=2, level=None):
    n[0] += 1
    d = Doc.create(os.path.join(TD, f"d{n[0]}"), w, h, ppu, 7, engine_level=level)
    for op in ops: d.append(op)
    return d


def shape(id, sh, fill, layer="scene"): return {"op": "shape", "layer": layer, "id": id, "shape": sh, "fill": fill}
def disc(c, r): return {"type": "ellipse", "c": c, "r": [r, r]}
def rect(x, y, w, h): return {"type": "poly", "points": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]}
def ball(mat="metal", id="b", c=(150, 150), r=90, **o): return [shape(id, disc(list(c), r), mat if mat in PAL else "bg")], {id: dict({"material": mat}, **o)}


def mat_pass(items, surf, id="mp", t="soft", **k): return {"op": "material_pass", "id": id, "items": items, "treatment": t, "surfaces": surf, **k}
def edge_pass(items, id="ep", **k): return {"op": "edge_pass", "id": id, "items": items, **k}


def mats_of(st, role=None, owner=None):
    return [it for L in st.layers for it in core.raw_items(L) if isinstance(it.get("material"), dict) and (role is None or it["material"]["role"] == role) and (owner is None or it["material"]["owner"] == owner)]


def geom_of(it):
    from shapely.ops import unary_union
    return unary_union([g for g, _, _ in it["pieces"]])


def chash(st): return hashlib.sha1(R.composite(st, None).tobytes()).hexdigest()[:16]


def find(st, iid):
    return next((it for L in st.layers for it in core.raw_items(L) if it["id"] == iid), None)


def edge_check(st):
    for key, _m, table in OPS.load_plugins("checks", "CHECKS"):
        if key.endswith("/edges"): return table["edges"](st, {})
    raise RuntimeError(str(OPS.LOAD_ERRORS))


def pal_cases():
    C.case("ten_material_classes", all(k in MT.MATERIALS for k in ("skin", "hair", "fabric", "leather", "metal", "wood", "stone", "glass", "ceramic", "water")), sorted(MT.MATERIALS))
    for a, b in (("cloth_silk", "satin"), ("metal_gold", "gold"), ("cloth_matte", "fabric"), ("metal_polished", "metal"), ("wrap_grip", "fabric")):
        C.case(f"artdirection_name_{a}", MT.resolve(a)[0] == b, MT.resolve(a)[0])
    C.case("no_material_is_none", MT.resolve("flame") == (None, None) and MT.resolve(None) == (None, None))
    try:
        MT.resolve("plasma"); C.case("unknown_material_rejected", False, "no error")
    except BadOp: C.case("unknown_material_rejected", True)


def all_materials_clip():
    for m in MATNAMES:
        ops, surf = ball(m)
        d = mk(BASE + ops + [KEY, mat_pass(["b"], surf)])
        st = d.state(); items = mats_of(st, owner="b")
        C.case(f"{m}_makes_marks", len(items) > 0, [i["id"] for i in items])
        owner = find(st, "b")["geom"]; worst = 0.0
        for it in items:
            g = geom_of(it)
            if not g.is_empty: worst = max(worst, g.difference(owner).area / max(g.area, 1e-6))
        C.case(f"{m}_marks_clipped_to_owner", worst < 0.005, f"worst escape {worst:.4f}")


def roughness_sweep():
    A = []
    for r in (0.12, 0.3, 0.6):
        ops, surf = ball("ceramic", roughness=r)
        d = mk(BASE + ops + [KEY, mat_pass(["b"], surf, specular=True, env=False, reflect=False, texture=False, t="cel")])
        st = d.state(); sp = mats_of(st, "specular")
        A.append(geom_of(sp[0]).area if sp else 0.0)
    C.case("rougher_highlight_is_larger_but_not_equal", A[0] < A[1] < A[2], A)
    d = mk(BASE + ball("skin")[0] + [KEY, mat_pass(["b"], ball("skin")[1], env=False, t="cel")]); st = d.state()
    sp = mats_of(st, "specular"); dark_side = geom_of(sp[0]).centroid if sp else None
    C.case("highlight_on_the_lit_side", dark_side is not None and dark_side.x < 150 and dark_side.y < 150, str(dark_side))


def highlight_follows_surface():
    # a cylinder's streak runs along its axis whichever way the axis tilts
    def pts(a):
        ca, sa = np.cos(a), np.sin(a); cx, cy, hw, hh = 150, 150, 40, 110
        return [[cx + x * ca - y * sa, cy + x * sa + y * ca] for x, y in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))]
    def axis(a):
        d = mk(BASE + [shape("c", {"type": "poly", "points": pts(a)}, "satin"), KEY, mat_pass(["c"], {"c": {"material": "satin", "form": "cylinder"}}, t="cel", env=False)]); st = d.state()
        sp = mats_of(st, "specular")
        if not sp: return None
        g = geom_of(sp[0]); xy = np.vstack([np.asarray(p.exterior.coords) for p in (g.geoms if hasattr(g, "geoms") else [g])]); v = np.linalg.svd(xy - xy.mean(0), full_matrices=False)[2][0]; return v
    v0 = axis(0.0); v1 = axis(0.6)
    C.case("streak_follows_upright_axis", v0 is not None and abs(v0[1]) > 0.85, str(v0))
    C.case("streak_follows_turned_axis", v1 is not None and abs(np.array([-np.sin(0.6), np.cos(0.6)]) @ v1) > 0.85, str(v1))
    # the highlight moves with the light through `update`, and only the material items are regenerated
    ops, surf = ball("ceramic")
    d = mk(BASE + ops + [KEY, mat_pass(["b"], surf, env=False, t="cel")])
    st0 = d.state(); c0 = geom_of(mats_of(st0, "specular")[0]).centroid; base0 = chash(st0)
    r = DEP.update(d, {"target": "key", "set": {"dir": [0.7, -0.5, 0.5]}})
    C.case("light_update_runs", r["result"] in ("PASS", "WARN"), r.get("result"))
    st1 = d.state(); sp = mats_of(st1, "specular"); c1 = geom_of(sp[0]).centroid if sp else None
    C.case("highlight_moves_with_the_light", c1 is not None and c1.x > c0.x + 20, f"{c0} -> {c1}")


def folds_and_satin():
    F = [{"points": [[120, 60], [125, 150], [115, 240]]}, {"points": [[200, 60], [195, 150], [205, 240]]}]
    ops = BASE + [shape("s", rect(60, 40, 180, 220), "satin"), {"op": "stroke", "layer": "folds", "id": "f1", "gesture": {"g": "points", "points": [[120, 60], [125, 150], [115, 240]]}, "color": "ink"}, KEY]
    d = mk(ops + [mat_pass(["s"], {"s": {"material": "satin", "folds": ["f1"], "fold_width": 12}}, t="cel", env=False, texture=False)])
    st = d.state(); sp = mats_of(st, "specular", "s")
    C.case("satin_makes_highlight_along_fold", len(sp) > 0)
    C.case("fold_shading_exists", any(mats_of(st, "fold")))
    c0 = geom_of(sp[0]).centroid if sp else None
    r = DEP.update(d, {"target": "f1", "set": {"gesture": {"g": "points", "points": [[190, 60], [195, 150], [185, 240]]}}})
    C.case("fold_edit_update_runs", r["result"] in ("PASS", "WARN"), r.get("problems")[:2] if r.get("problems") else r.get("result"))
    st1 = d.state(); sp1 = mats_of(st1, "specular", "s"); c1 = geom_of(sp1[0]).centroid if sp1 else None
    C.case("satin_highlight_follows_a_fold_edit", c0 is not None and c1 is not None and c1.x > c0.x + 15, f"{c0} -> {c1}")
    # matte cloth shows folds too: no flat plate
    d = mk(BASE + [shape("s", rect(60, 40, 180, 220), "fabric"), KEY, mat_pass(["s"], {"s": {"material": "fabric", "folds": F}}, t="cel")]); st = d.state()
    C.case("matte_fabric_folds_shade_it", any(mats_of(st, "fold")), [i["id"] for i in mats_of(st)])


def metal_planes():
    def dark_of(mp): return geom_of(mp[0]).area if mp else 0.0
    # a bevelled plate: its centre is one plane; the bands live on the chamfers and on the sphere's horizon
    d = mk(BASE + [shape("p", rect(60, 60, 180, 180), "metal"), KEY, mat_pass(["p"], {"p": {"material": "metal", "form": "bevel", "bevel": 16}}, t="cel")]); st = d.state()
    m = mats_of(st, "reflection", "p")
    C.case("metal_plate_has_plane_reflections", len(m) > 0, [i["id"] for i in m])
    centre_hit = 0
    from shapely.geometry import box
    cb = box(120, 120, 180, 180)
    for it in m: centre_hit += geom_of(it).intersection(cb).area
    C.case("plate_centre_reads_one_plane", (centre_hit < 0.02 * cb.area) or (centre_hit > 0.98 * cb.area), centre_hit / cb.area)
    ops, surf = ball("metal")
    d = mk(BASE + ops + [KEY, mat_pass(["b"], surf, t="cel")]); st = d.state(); ids = [i["id"] for i in mats_of(st, "reflection")]
    C.case("sphere_has_dark_and_light_bands", any("env_dark" in x for x in ids) and any("env_light" in x for x in ids), ids)
    d = mk(BASE + [shape("c", rect(110, 40, 80, 220), "metal"), KEY, mat_pass(["c"], {"c": {"material": "metal", "form": "cylinder"}}, t="cel")]); st = d.state()
    it = next(i for i in mats_of(st, "reflection") if "env_light" in i["id"]); g = geom_of(it)
    xs = np.vstack([np.asarray(p.exterior.coords) for p in (g.geoms if hasattr(g, "geoms") else [g])])
    C.case("cylinder_streak_runs_along_it", np.ptp(xs[:, 1]) > 3 * np.ptp(xs[:, 0]) if g.area else False, (float(np.ptp(xs[:, 1])), float(np.ptp(xs[:, 0]))))


def transparency():
    ops = BASE + [shape("bg", rect(0, 0, 300, 300), "white"), shape("stripe", rect(0, 100, 300, 40), "red"), shape("g", {"type": "ellipse", "c": [150, 150], "r": [70, 90]}, "glass"), KEY]
    d = mk(ops + [mat_pass(["g"], {"g": {"material": "glass"}})]); st = d.state()
    tr = mats_of(st, "transmission", "g")
    C.case("glass_shows_what_is_behind", any("behind" in i["id"] for i in tr), [i["id"] for i in tr])
    behind = next(i for i in tr if "behind" in i["id"]); red = PAL["red"]
    C.case("glass_redraws_the_stripe_tinted", any(c.lower() == red for g, c, o in behind["pieces"]), sorted({c for g, c, o in behind["pieces"]})[:5])
    a = R.composite(st, None); ppu = int(st.ppu); mid = a[int(150 * ppu), int(150 * ppu)]
    C.case("stripe_seen_through_glass", float(mid[0]) > float(mid[2]) + 0.05, mid.tolist())
    s = st.layer("scene"); stripe_y = {g.bounds[1] for g, c, o in behind["pieces"] if c.lower() == red}
    C.case("refraction_bends_it", any(abs(y - 100) > 0.5 for y in stripe_y), sorted(stripe_y)[:5])
    d2 = mk(ops + [mat_pass(["g"], {"g": {"material": "ceramic"}})]); st2 = d2.state(); a2 = R.composite(st2, None)
    C.case("opaque_material_hides_it", float(a2[int(150 * ppu), int(150 * ppu)][0]) < float(mid[0]) - 0.04 or abs(float(a2[int(150 * ppu), int(150 * ppu)][0]) - float(a[int(150 * ppu), int(150 * ppu)][0])) > 0.05)


def translucency():
    ops = BASE + [shape("veil", {"type": "ellipse", "c": [150, 150], "r": [14, 110]}, "skin"), {"op": "light_guide", "id": "back", "as": "key", "dir": [0.1, -0.3, -0.9]}]
    st = mk(ops + [mat_pass(["veil"], {"veil": {"material": "skin"}}, t="soft")]).state()
    C.case("back_light_glows_through_a_thin_part", any(i["id"].endswith("_transmit") for i in mats_of(st, "translucency")), [i["id"] for i in mats_of(st)])
    ops = BASE + [shape("veil", {"type": "ellipse", "c": [150, 150], "r": [14, 110]}, "skin"), KEY]
    st = mk(ops + [mat_pass(["veil"], {"veil": {"material": "skin"}}, t="soft")]).state()
    C.case("front_light_does_not", not any(i["id"].endswith("_transmit") for i in mats_of(st, "translucency")), [i["id"] for i in mats_of(st)])
    ops = BASE + [shape("bg", rect(0, 0, 300, 300), "white"), shape("stripe", rect(0, 130, 300, 40), "red"), shape("v", rect(90, 60, 120, 180), "fabric"), KEY]
    st = mk(ops + [mat_pass(["v"], {"v": {"material": "sheer"}})]).state(); tr = [i for i in mats_of(st, "transmission") if "behind" in i["id"]]
    C.case("sheer_shows_the_body_unbent", bool(tr) and any(abs(g.bounds[1] - 130) < 0.5 for g, c, o in tr[0]["pieces"] if c.lower() == PAL["red"]), [g.bounds[1] for g, c, o in tr[0]["pieces"]][:4] if tr else None)


def reflections_clip():
    floor = {"material": "wood", "plane": {"type": "floor", "y": 200, "z": -40, "slope": 0.5}, "reflects": ["post"], "roughness": 0.12}
    ops = BASE + [shape("fl", rect(0, 200, 300, 100), "wood"), shape("post", rect(120, 80, 60, 150), "metal"), KEY]
    surfs = {"fl": floor, "post": {"material": "metal", "form": "cylinder", "stand_on": "fl"}}
    d = mk(ops + [mat_pass(["fl", "post"], surfs, t="cel")]); st = d.state()
    m = [i for i in mats_of(st, "reflection", "fl") if "mirror" in i["id"]]
    C.case("floor_reflects_the_post", len(m) > 0, [i["id"] for i in mats_of(st, "reflection", "fl")])
    if m:
        g = geom_of(m[0]); owner = find(st, "fl")["geom"]
        C.case("reflection_inside_receiver", g.difference(owner).area < 0.01 * max(g.area, 1e-6), g.difference(owner).area)
        C.case("reflection_below_contact_line", g.bounds[1] >= 228, g.bounds)
        C.case("reflection_under_its_caster", 100 < g.centroid.x < 200, g.centroid.x)


def texture_scale():
    def speck_count(real, size):
        ops, surf = ball("stone", r=size, real_size=real, c=(150, 150))
        d = mk(BASE + ops + [KEY, mat_pass(["b"], surf, env=False, specular=False, t="cel", reflect=False, simplify=0)]); st = d.state(); t = [i for i in mats_of(st, "texture") if "speckle_dark" in i["id"]]
        if not t: return 0, None
        g = t[0]["pieces"][0][0]; n_ = len(getattr(g, "geoms", [g])); return n_, float(np.sqrt(g.area / max(n_, 1)))
    n1, s1 = speck_count(40, 90); n2, s2 = speck_count(20, 90)
    C.case("larger_world_scale_means_larger_features", n1 and n2 and s2 > s1 * 1.2, (n1, s1, n2, s2))
    n3, s3 = speck_count(40, 45)
    C.case("features_track_object_size", s3 is not None and s1 > s3 * 1.2, (s1, s3))
    # receding floor: finer at the far (upper) end
    d = mk(BASE + [shape("fl", rect(0, 60, 300, 240), "stone"), KEY, mat_pass(["fl"], {"fl": {"material": "stone", "plane": {"type": "floor", "y": 60, "z": -60, "slope": 0.9, "recede": 1}, "real_size": 60}}, env=False, reflect=False, specular=False, t="cel", simplify=0)]); st = d.state()
    t = [i for i in mats_of(st, "texture") if "speckle_dark" in i["id"]]
    if t:
        polys = list(getattr(t[0]["pieces"][0][0], "geoms", [t[0]["pieces"][0][0]])); sizes_top = [p.area for p in polys if p.centroid.y < 120]; sizes_bot = [p.area for p in polys if p.centroid.y > 240]
        C.case("floor_texture_converges_with_depth", sizes_top and sizes_bot and np.median(sizes_top) < np.median(sizes_bot), (len(sizes_top), len(sizes_bot)))


def simplification():
    counts = []
    for lvl in (0, 1, 2):
        ops, surf = ball("wood", real_size=8)
        d = mk(BASE + ops + [KEY, mat_pass(["b"], surf, t="cel", simplify=lvl, env=False)]); st = d.state()
        counts.append(sum(len(i["pieces"]) for i in mats_of(st, "texture")))
    C.case("three_simplification_levels_reduce_marks", counts[0] >= counts[1] > 0 == counts[2] or counts[0] > counts[2], counts)
    ops, surf = ball("metal")
    d2 = mk(BASE + ops + [KEY, mat_pass(["b"], surf, t="cel", simplify=2)]); d0 = mk(BASE + ops + [KEY, mat_pass(["b"], surf, t="cel", simplify=0)])
    C.case("graphic_metal_keeps_fewer_reflections", len(mats_of(d2.state(), "reflection")) < len(mats_of(d0.state(), "reflection")))


def swap_preserves():
    ops = BASE + [shape("b", disc([150, 150], 90), "satin"), KEY, {"op": "light_pass", "id": "lp", "items": ["b"], "treatment": "cel", "contact": False}]
    d = mk(ops + [mat_pass(["b"], {"b": {"material": "fabric"}}, t="cel", label="mp")]); st0 = d.state()
    lit0 = [(it["id"], id(it["pieces"]), [g.wkt[:30] for g, _, _ in it["pieces"]]) for L in st0.layers for it in core.raw_items(L) if "light" in it]
    base0 = find(st0, "b")["geom"].wkt
    r = DEP.update(d, {"target": "mp", "set": {"surfaces": {"b": {"material": "metal"}}}})
    C.case("swap_update_runs", r["result"] in ("PASS", "WARN"), r.get("result"))
    st1 = d.state()
    C.case("swap_keeps_construction", find(st1, "b")["geom"].wkt == base0)
    lit1 = [(it["id"], [g.wkt[:30] for g, _, _ in it["pieces"]]) for L in st1.layers for it in core.raw_items(L) if "light" in it]
    C.case("swap_keeps_the_lighting", [(a, c) for a, b, c in lit0] == lit1, (len(lit0), len(lit1)))
    C.case("swap_changes_the_material_marks", all(i["material"]["material"] == "metal" for i in mats_of(st1)), [i["id"] for i in mats_of(st1)][:4])
    C.case("swap_replaces_old_marks", not any("fabric" == i["material"]["material"] for i in mats_of(st1)))


def _edge_scene(style, extra=None, focal=None, atmosphere=None, surfaces=None):
    ops = BASE + [shape("bgc", rect(0, 0, 300, 300), "bg"), shape("fl", rect(0, 210, 300, 90), "wood"), shape("b", disc([150, 150], 70), "fabric"),
                  {"op": "stroke", "layer": "ink", "id": "b_line", "gesture": {"g": "points", "closed": True, "smooth": False, "points": [[150 + 70 * np.cos(t), 150 + 70 * np.sin(t)] for t in np.linspace(0, 6.28, 48)[:-1]]}, "color": "ink"}, KEY,
                  {"op": "light_pass", "id": "lp", "items": ["fl", "b"], "treatment": "soft", "surfaces": {"fl": {"plane": {"type": "floor", "y": 210, "z": -30}}, "b": {"stand_on": "fl"}}, "contact": False}]
    k = {"ink": ["ink"], **(extra or {})}
    return ops + [edge_pass(["fl", "b"], style=style, focal=focal or [150, 150], focal_r=40, surfaces={"fl": {"plane": {"type": "floor", "y": 210, "z": -30}}, **(surfaces or {})}, **k)]


def edge_modes_and_roles():
    d = mk(_edge_scene("soft")); st = d.state(); em = find(st, "b")["edge_map"]
    C.case("edge_map_stored", len(em["P"]) > 20)
    roles = set(em["role"]); fills = set(em["fill"]); inks = set(em["ink"])
    C.case("turning_and_contact_roles", "turning" in roles and "contact" in roles, sorted(roles))
    C.case("modes_vary_along_the_contour", len(fills | inks) >= 3, (sorted(fills), sorted(inks)))
    P_ = np.asarray(em["P"]); ink = np.asarray(em["ink"], dtype=object); role = np.asarray(em["role"], dtype=object)
    C.case("contact_edge_carries_weight", (ink[role == "contact"] == "hard").mean() > 0.8, (ink[role == "contact"] == "hard").mean())
    C.case("turning_edge_is_not_hard", (ink[role == "turning"] == "hard").mean() < 0.3, sorted(set(ink[role == "turning"])))
    # the broken/lost/hard/soft/firm modes, all reachable through spans
    d = mk(_edge_scene("soft", extra={"spans": [{"at": [150, 80], "r": 30, "fill": "lost", "ink": "lost", "why": "test"}, {"at": [220, 150], "r": 30, "ink": "broken", "fill": "broken"}, {"at": [80, 150], "r": 30, "ink": "soft", "fill": "soft"}, {"at": [150, 215], "r": 30, "ink": "hard"}]})); st = d.state()
    info = st.op_info
    C.case("all_modes_applied_through_spans", len(info.get("forced_spans", [])) == 4, info.get("forced_spans"))
    ln = find(st, "b_line"); ops_ = np.concatenate([np.asarray(o, float) for o in (ln.get("opacity") or []) if o is not None]) if ln.get("opacity") else np.ones(1)
    C.case("lost_span_drops_the_line", ops_.min() < 0.3, float(ops_.min()))


def fill_vs_ink():
    d0 = mk(_edge_scene("soft", extra={"ink": False})); d1 = mk(_edge_scene("soft", extra={"fill": False}))
    s0 = d0.state(); s1 = d1.state()
    ink0 = find(s0, "b_line"); ink_base = None
    C.case("fill_only_leaves_ink_untouched", ink0.get("opacity") is None or all(o is None for o in ink0.get("opacity", [])) or all(all(v >= 0.999 for v in o) for o in ink0.get("opacity", []) if o), ink0.get("opacity"))
    b0 = find(mk(_edge_scene("soft")[:-1]).state(), "b"); b1 = find(s1, "b"); C.case("ink_only_leaves_fill_untouched", len(b1["pieces"]) == len(b0["pieces"]) and all(a[0].equals(c[0]) for a, c in zip(b1["pieces"], b0["pieces"])), len(b1["pieces"]))


def focal_depth_and_atmosphere():
    d = mk(_edge_scene("soft", focal=[150, 90])); st = d.state(); em = find(st, "b")["edge_map"]; P_ = np.asarray(em["P"]); ink = np.asarray(em["ink"], dtype=object)
    near = np.hypot(*(P_ - [150, 90]).T) < 40
    far = np.hypot(*(P_ - [150, 90]).T) > 80
    sharp = lambda m: np.isin(m, ("hard", "firm")).mean() if len(m) else 0
    C.case("focal_edges_sharper_than_far", sharp(ink[near]) >= sharp(ink[far]), (float(sharp(ink[near])), float(sharp(ink[far]))))
    a = mk(_edge_scene("soft", surfaces={"b": {"depth": 0.9}})); b = mk(_edge_scene("soft", surfaces={"b": {"depth": 0.0}}))
    sa, sb = a.state(), b.state(); oa = np.concatenate([np.asarray(o, float) for o in find(sa, "b_line").get("opacity", []) if o]) if find(sa, "b_line").get("opacity") else np.ones(1)
    ob = np.concatenate([np.asarray(o, float) for o in find(sb, "b_line").get("opacity", []) if o]) if find(sb, "b_line").get("opacity") else np.ones(1)
    C.case("depth_softens_ink", oa.mean() < ob.mean() - 0.02, (float(oa.mean()), float(ob.mean())))
    def rung(depth):      # on a wall close to the ball's value, where the fill is allowed to feather
        ops = BASE + [shape("w", rect(0, 0, 300, 300), "fabric"), shape("b", disc([150, 150], 70), "fabric"), {"op": "stroke", "layer": "ink", "id": "l", "gesture": {"g": "points", "closed": True, "smooth": False, "points": [[150 + 70 * np.cos(t), 150 + 70 * np.sin(t)] for t in np.linspace(0, 6.28, 48)[:-1]]}, "color": "ink"}, KEY, edge_pass(["b"], style="soft", ink=["ink"], surfaces={"b": {"depth": depth}})]
        return len(find(mk(ops).state(), "b")["pieces"])
    C.case("depth_widens_fill_feather", rung(0.9) > rung(0.0), (rung(0.9), rung(0.0)))
    ops = BASE + [shape("far", rect(30, 40, 90, 200), "stone"), shape("near", rect(170, 40, 90, 200), "stone"), edge_pass(["far", "near"], style="soft", query=True, atmosphere={"start": 0.3})]
    rows = {r["id"]: r["depth"] for r in mk(ops).state().op_info["surfaces"]}
    C.case("atmosphere_depth_from_paint_order", rows["far"] > rows["near"] == 0.0, rows)


def omission_defended():
    # a dark ball against a dark wall on its shadow side loses the edge; on a light background it keeps it
    def losts(col):
        ops = BASE + [shape("w", rect(0, 0, 300, 300), col), shape("b", disc([150, 150], 80), "fabric"), {"op": "stroke", "layer": "ink", "id": "l", "gesture": {"g": "points", "closed": True, "smooth": False, "points": [[150 + 80 * np.cos(t), 150 + 80 * np.sin(t)] for t in np.linspace(0, 6.28, 48)[:-1]]}, "color": "ink"}, KEY, {"op": "light_pass", "id": "lp", "items": ["b"], "treatment": "soft", "contact": False}, edge_pass(["b"], style="soft", ink=["ink"])]
        st = mk(ops).state(); em = find(st, "b")["edge_map"]; ink = np.asarray(em["ink"], dtype=object); dL = np.asarray(em["dL"])
        return float((ink == "lost").mean()), float(dL.min()), float(dL[ink == "lost"].max() if (ink == "lost").any() else 0)
    similar = losts("dark"); contrast = losts("white")
    C.case("lost_only_where_value_closes_the_shape", similar[0] > contrast[0], (similar, contrast))
    C.case("lost_defended_by_contrast", similar[2] < 20.0, similar)


def budget_and_structure():
    ops = BASE + [shape("near", rect(30, 60, 110, 160), "stone"), shape("far", rect(170, 60, 110, 160), "stone"), KEY]
    surf = {"near": {"material": "stone", "real_size": 40}, "far": {"material": "stone", "real_size": 40}}
    base = ops + [mat_pass(["near", "far"], surf, t="cel", simplify=0)]
    d0 = mk(base + [edge_pass(["near", "far"], style="soft", focal=[85, 140], focal_r=60, ink=False, surfaces={"near": {"depth": 0.1}, "far": {"depth": 0.9}})]); s0 = d0.state()
    t_far0 = sum(len(i["pieces"]) for i in mats_of(s0, "texture", "far")); t_near0 = sum(len(i["pieces"]) for i in mats_of(s0, "texture", "near"))
    d1 = mk(base + [edge_pass(["near", "far"], style="soft", focal=[85, 140], focal_r=60, ink=False, surfaces={"near": {"depth": 0.1}, "far": {"depth": 0.9}}, budget={"focal": 1.0, "subject": 1.0, "far": 0.3})]); s1 = d1.state()
    t_far1 = sum(len(i["pieces"]) for i in mats_of(s1, "texture", "far")); t_near1 = sum(len(i["pieces"]) for i in mats_of(s1, "texture", "near"))
    C.case("budget_cuts_far_texture", t_far1 < t_far0, (t_far0, t_far1))
    C.case("budget_keeps_focal_detail", t_near1 >= t_near0, (t_near0, t_near1))
    C.case("budget_reported", bool(s1.op_info.get("budget")), s1.op_info.get("budget"))
    # structural vs texture: long fold lines are structure, short flecks are texture
    ops = BASE + [shape("b", rect(40, 40, 220, 220), "fabric"), KEY]
    ops += [{"op": "stroke", "layer": "ink", "id": "fold_line", "gesture": {"g": "points", "points": [[60, 60], [80, 160], [70, 240]]}, "color": "ink"}]
    ops += [{"op": "stroke", "layer": "ink", "id": f"fleck{i}", "gesture": {"g": "points", "points": [[100 + i * 18, 120], [106 + i * 18, 126]]}, "color": "ink"} for i in range(5)]
    d = mk(ops + [edge_pass(["b"], style="soft", ink=["ink"], focal=[60, 60], focal_r=30)]); st = d.state(); info = st.op_info.get("ink")
    C.case("structural_and_texture_lines_classified", info and info["structural"] >= 1 and info["texture"] >= 4, info)


def clean_protection():
    d = mk(_edge_scene("clean")); st = d.state(); em = find(st, "b")["edge_map"]
    C.case("clean_keeps_every_fill_edge_hard", set(em["fill"]) == {"hard"}, sorted(set(em["fill"])))
    C.case("clean_never_loses_ink", not ({"lost", "broken"} & set(em["ink"])), sorted(set(em["ink"])))
    pieces0 = len(find(mk(_edge_scene("clean")[:-1]).state(), "b")["pieces"])
    b = find(st, "b"); C.case("clean_leaves_fill_pieces_alone", len(b["pieces"]) == pieces0, (len(b["pieces"]), pieces0))
    C.case("clean_is_not_flagged", not [p for p in edge_check(st)[0] if p["code"] == "EDGE_CRISP_SOFTENED"])
    d = mk(_edge_scene("clean", extra={"spans": [{"at": [150, 80], "r": 30, "fill": "soft", "ink": "lost"}]})); st = d.state(); codes = [p["code"] for p in st.problems] if hasattr(st, "problems") else []
    C.case("clean_span_refused_without_force", find(st, "b")["edge_map"]["fill"].count("soft") == 0 and len(find(st, "b")["pieces"]) == pieces0)
    # speed protection: the EDGE_MONO a clean style would earn is switched off
    import speed as SP
    pm = R.composite(st, None); out, stats = SP.edges(pm, "#8d8a86", protect=True)
    C.case("speed_protects_clean_contours", not [p for p in out if p["code"] in ("EDGE_MONO", "EDGE_RUN")] and stats.get("crisp_protected"), [p["code"] for p in out])


def planted():
    # uniform contour
    d = mk(_edge_scene("soft")); st = copy.deepcopy(d.state()) if False else d.state()
    it = find(st, "b"); em = it["edge_map"]; em["ink"] = ["firm"] * len(em["ink"]); em["fill"] = ["firm"] * len(em["fill"])
    C.case("planted_uniform_contour", any(p["code"] == "EDGE_UNIFORM_CONTOUR" for p in edge_check(st)[0]))
    d = mk(_edge_scene("clean")); st = d.state(); it = find(st, "b"); em = it["edge_map"]; em["fill"] = ["soft"] * len(em["fill"])
    C.case("planted_clean_style_softened", any(p["code"] == "EDGE_CRISP_SOFTENED" for p in edge_check(st)[0]))
    d = mk(_edge_scene("soft")); st = d.state(); it = find(st, "b"); em = it["edge_map"]; em["ink"] = ["lost"] * len(em["ink"]); em["dL"] = [40.0] * len(em["ink"])
    C.case("planted_lost_across_contrast", any(p["code"] == "EDGE_LOST_UNDEFENDED" for p in edge_check(st)[0]))
    # competing detail: dense far texture, none near
    ops = BASE + [shape("near", rect(30, 60, 110, 160), "fabric"), shape("far", rect(170, 60, 110, 160), "stone"), KEY, mat_pass(["near", "far"], {"near": {"material": "fabric", "real_size": 600}, "far": {"material": "stone", "real_size": 40}}, t="cel", simplify=0), edge_pass(["near", "far"], style="soft", ink=False, surfaces={"near": {"depth": 0.1}, "far": {"depth": 0.9}})]
    st = mk(ops).state()
    C.case("planted_far_detail_competes", any(p["code"] == "DETAIL_COMPETE" for p in edge_check(st)[0]), [p["code"] for p in edge_check(st)[0]])
    # a declared material with no marks on a big surface
    d = mk(BASE + [shape("big", rect(20, 20, 260, 260), "fabric"), {"op": "entity", "id": "dress", "kind": "object", "material": "fabric"}, {"op": "link", "entity": "dress", "items": ["big"], "role": "base"}])
    st = d.state()
    C.case("planted_flat_material_patch", any(p["code"] == "MATERIAL_FLAT" for p in edge_check(st)[0]), [p["code"] for p in edge_check(st)[0]])
    # reflection that escaped its receiver
    floor = {"material": "wood", "plane": {"type": "floor", "y": 200, "z": -40, "slope": 0.5}, "reflects": ["post"], "roughness": 0.12}
    ops = BASE + [shape("fl", rect(0, 200, 300, 100), "wood"), shape("post", rect(120, 80, 60, 150), "metal"), KEY, mat_pass(["fl", "post"], {"fl": floor, "post": {"material": "metal", "stand_on": "fl"}}, t="cel")]
    st = mk(ops).state()
    ms = [i for i in mats_of(st, "reflection", "fl") if "mirror" in i["id"]]
    if ms:
        from shapely import affinity
        ms[0]["pieces"] = [(affinity.translate(g, 0, -150), c, o) for g, c, o in ms[0]["pieces"]]
    C.case("planted_escaped_reflection", any(p["code"] == "REFLECTION_ESCAPE" for p in edge_check(st)[0]), [p["code"] for p in edge_check(st)[0]])
    # a clean run of the same scene has no complaints
    st = mk(_edge_scene("soft")).state(); codes = [p["code"] for p in edge_check(st)[0]]
    C.case("good_doc_is_quiet", not ({"EDGE_LOST_UNDEFENDED", "REFLECTION_ESCAPE", "MATERIAL_FLAT"} & set(codes)), codes)


def replay_stable():
    ops, surf = ball("wood")
    d = mk(BASE + ops + [KEY, mat_pass(["b"], surf), edge_pass(["b"], style="soft", ink=False)])
    a = chash(d.state()); b = chash(d.state(upto_new=None) if False else d.state())
    C.case("replay_is_deterministic", a == b, (a, b))
    d2 = mk(BASE + ops + [KEY, mat_pass(["b"], surf), edge_pass(["b"], style="soft", ink=False)])
    C.case("same_log_same_picture", chash(d2.state()) == a)


def errors_and_query():
    ops, surf = ball("metal")
    try:
        mk(BASE + ops + [KEY, {"op": "material_pass", "id": "mp", "items": ["b"], "surfaces": {"b": {"material": "plasma"}}}]).state(); C.case("bad_material_is_an_op_error", False, "no error")
    except BadOp: C.case("bad_material_is_an_op_error", True)
    try:
        mk(BASE + ops + [edge_pass(["b"], style="quilted")]).state(); C.case("bad_style_is_an_op_error", False)
    except BadOp: C.case("bad_style_is_an_op_error", True)
    d0 = mk(BASE + ops + [KEY]); a = chash(d0.state())
    d1 = mk(BASE + ops + [KEY, edge_pass(["b"], style="soft", query=True)]); st = d1.state()
    C.case("edge_query_changes_nothing", chash(st) == a and st.op_info.get("query") is True)


for fn in (pal_cases, all_materials_clip, roughness_sweep, highlight_follows_surface, folds_and_satin, metal_planes, transparency, translucency, reflections_clip, texture_scale, simplification, swap_preserves,
           edge_modes_and_roles, fill_vs_ink, focal_depth_and_atmosphere, omission_defended, budget_and_structure, clean_protection, planted, replay_stable, errors_and_query):
    C.guard(fn.__name__, fn)
C.finish()
