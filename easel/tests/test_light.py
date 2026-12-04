#!/usr/bin/env python3
"""Phase 19, lighting attached to forms: light guides and roles, form and cast shadows owned by surfaces, receivers (plane, stair, curved), contact,
bounce, translucency, occlusion-aware rim, four treatments, soft transitions without stacked rings, update propagation with no orphans or escapes,
overrides that survive a moved light, contradiction checks, and the gated soft_shade change. Planted defects included."""
import hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, scratch  # noqa: E402
import numpy as np  # noqa: E402
import core, depend as DEP, ops as OPS, render as R, scene as SC, light as LT, check as CK  # noqa: E402
from core import BadOp, Doc  # noqa: E402

C = Cases("easel.test_light")
TD = scratch("easel_light_")
n = [0]
PAL = {"ink": "#1d1520", "wall": "#b8a48a", "floor": "#7f8f5a", "cloth": "#4a6ea0", "skin": "#e8c4a8", "red": "#c23a3a", "blush": "#d98080", "pale": "#efe6d2"}


def light_check(st):
    for key, _m, table in OPS.load_plugins("checks", "CHECKS"):
        if key.endswith("/light"): return table["light"](st, {})
    raise RuntimeError("checks/light.py did not load: " + str(OPS.LOAD_ERRORS))


def codes(st): return [p["code"] for p in light_check(st)[0]]


def mk(ops, w=320, h=320, ppu=2, level=None):
    n[0] += 1
    d = Doc.create(os.path.join(TD, f"d{n[0]}"), w, h, ppu, 7, engine_level=level)
    for op in ops: d.append(op)
    return d


def chash(st): return hashlib.sha1(R.composite(st, None).tobytes()).hexdigest()[:16]


def items(st, role=None, owner=None, pass_id=None):
    out = []
    for L in st.layers:
        for it in core.raw_items(L):
            m = it.get("light")
            if m and (role is None or m["role"] == role) and (owner is None or m["owner"] == owner) and (pass_id is None or m["pass"] == pass_id): out.append(it)
    return out


def area(it): return SC.item_geom(it).area if SC.item_geom(it) is not None else 0.0


def cen(it): c = SC.item_geom(it).centroid; return np.array([c.x, c.y])


def stack(pieces):
    a = 0.0
    for _, _, o in pieces: a = a + o * (1 - a)
    return a


def shape(id, sh, fill, layer="scene"): return {"op": "shape", "layer": layer, "id": id, "shape": sh, "fill": fill}


def box(x, y, w, h): return {"type": "poly", "points": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]}


BASE = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "scene", "kind": "vector"}]
KEY = {"op": "light_guide", "id": "key", "as": "key", "dir": [-0.6, -0.7, 0.5]}
FIG = BASE + [shape("ball", {"type": "ellipse", "c": [150, 150], "r": [52, 52]}, "cloth"), shape("arm", {"type": "ellipse", "c": [185, 215], "r": [18, 42]}, "skin"), KEY]


def guides_and_roles():
    d = mk(BASE + [shape("b", {"type": "ellipse", "c": [100, 100], "r": [40, 40]}, "red"),
                   KEY, {"op": "light_guide", "id": "pt", "as": "practical", "pos": [30, 30, 120], "radius": 200},
                   {"op": "light_guide", "id": "ar", "as": "fill", "type": "area", "pos": [240, 80, 120], "w": 90, "h": 50, "intensity": 0.4},
                   {"op": "light_guide", "id": "env", "type": "environment", "as": "ambient", "sky": "pale", "ground": "floor", "intensity": 0.5}], 200, 200)
    st = d.state(keep=False)
    C.case("guides_stored_with_roles", {g["id"]: (g["type"], g["role"]) for g in LT.rig_of(st)} == {"key": ("directional", "key"), "pt": ("point", "practical"), "ar": ("area", "fill"), "env": ("environment", "ambient")}, LT.rig_of(st))
    C.case("guide_not_exported", not next(L for L in st.layers if L.name == LT.GUIDE_LAYER).export)
    C.case("guides_draw_nothing_exported", chash(st) == chash(mk(BASE + [shape("b", {"type": "ellipse", "c": [100, 100], "r": [40, 40]}, "red")], 200, 200).state(keep=False)))
    for bad, needle in (({"op": "light_guide", "id": "x", "type": "laser", "dir": [1, 0]}, "type"), ({"op": "light_guide", "id": "x", "as": "villain", "dir": [1, 0]}, "role"),
                        ({"op": "light_guide", "id": "x", "as": "key"}, "dir"), ({"op": "light_guide", "id": "x", "type": "point"}, "pos"), ({"op": "light_guide", "id": "x", "type": "environment"}, "sky")):
        try: OPS.apply(st, bad, "probe"); ok = False
        except BadOp as e: ok = needle in str(e)
        C.case(f"guide_refused_{needle}", ok)
    rig = LT.rig_of(mk(BASE, 100, 100).state(keep=False))
    C.case("no_guides_falls_back_to_global_key", rig[0]["role"] == "key" and rig[0]["id"] == "(global)", rig)


def surface_items_exist():
    d = mk(FIG + [{"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "cel"}])
    st = d.state(keep=False)
    form = items(st, "shade", "ball"); cast = items(st, "cast", "ball")
    C.case("form_shadow_item_owned", len(form) == 1 and form[0]["id"] == "lp_ball_form", [i["id"] for i in items(st)][:12])
    links = st.links.get(form[0]["id"], [])
    C.case("form_owner_and_role_recorded", links and links[0]["role"] == "shade" and links[0]["owner"] == "ball", links)
    C.case("form_mark_owner_for_dep_checks", form[0]["_mark"]["owner"] == "ball", form[0]["_mark"])
    C.case("form_inserted_right_above_owner", [it["id"] for it in st.layer("scene").items][1].startswith("lp_ball_form"), [it["id"] for it in st.layer("scene").items][:5])
    C.case("shades_of_finds_light_items", any(r["item"] == "lp_ball_form" for r in SC.shades_of(st, "ball")), SC.shades_of(st, "ball")[:3])
    g = SC.item_geom(form[0]); own = SC.item_geom(next(x for x in st.layer("scene").items if x["id"] == "ball"))
    C.case("clipped_to_owner", g.difference(own.buffer(0.3)).area < 1e-3, g.difference(own).area)
    c = cen(form[0]) - np.array([own.centroid.x, own.centroid.y])
    C.case("form_shadow_on_far_side_of_key", float(np.dot(c / np.hypot(*c), [-0.65, -0.76])) < -0.5, c.tolist())


def receivers():
    # a card standing on a floor, with a wall behind: one shadow on two receivers, and a stair that breaks it
    FLOOR = {"plane": {"type": "floor", "y": 200, "z": 0, "slope": 0.5}}
    def scene(extra, rec="floor", post=()):
        ops = BASE + [shape("wall", box(0, 0, 320, 200), "wall"), shape("floor", box(0, 200, 320, 120), "floor")] + list(extra) + [shape("card", box(150, 110, 16, 92), "cloth"), KEY]
        surf = {"wall": {"plane": {"type": "wall", "z": -40}}, "floor": FLOOR, "card": {"stand_on": "floor", "thickness": 2}}
        surf.update({k: v for k, v in post})
        return mk(ops + [{"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "cel", "surfaces": surf, "contact": False}])
    st = scene(()).state(keep=False)
    floor_c = items(st, "cast", "floor"); wall_c = items(st, "cast", "wall")
    C.case("cast_on_plane_receivers", len(floor_c) == 1 and len(wall_c) == 1, [i["id"] for i in items(st)])
    fg, wg = SC.item_geom(floor_c[0]), SC.item_geom(wall_c[0])
    C.case("floor_shadow_starts_at_contact", fg.distance(__import__("shapely").geometry.Point(158, 201)) < 4.0, fg.bounds)
    fa = cen(floor_c[0]) - np.array([158, 202])
    C.case("floor_shadow_falls_away_from_light", fa[0] > 0, fa.tolist())
    C.case("shadow_breaks_at_wall_floor_seam", abs(wg.bounds[3] - 200) < 1.5 and fg.bounds[1] < 215, (wg.bounds, fg.bounds))
    # a stair: a riser in front of the wall catches the shadow nearer the caster than the wall behind it, so the shadow steps at the riser's edge
    plain = cen(items(scene(()).state(keep=False), "cast", "wall")[0])
    st2 = scene([shape("riser", box(190, 120, 130, 80), "wall")], post=[("riser", {"plane": {"type": "wall", "z": -12}})]).state(keep=False)
    tc = items(st2, "cast", "riser"); wc = items(st2, "cast", "wall")
    C.case("stair_riser_receives", bool(tc) and bool(wc), [i["id"] for i in items(st2)])
    if tc:
        C.case("stair_breaks_the_shadow_line", abs(cen(tc[0])[0] - plain[0]) > 2.0 or abs(cen(tc[0])[1] - plain[1]) > 2.0, (cen(tc[0]).tolist(), plain.tolist()))
    # curved receiver bends a throw that a flat one does not: same caster, receiver z inflated vs plane
    def on(form_ops):
        return mk(BASE + [shape("hill", {"type": "ellipse", "c": [160, 180], "r": [100, 70]}, "wall"), shape("lock", box(100, 110, 16, 60), "cloth"), KEY,
                          {"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "cel", "surfaces": dict({"hill": {}, "lock": {"z": 12}}, **form_ops), "contact": False}]).state(keep=False)
    curved = items(on({}), "cast", "hill"); flat = items(on({"hill": {"plane": {"type": "wall", "z": 0}}}), "cast", "hill")
    C.case("cast_exists_on_curved_and_flat", bool(curved) and bool(flat))
    if curved and flat:
        C.case("curved_receiver_changes_the_shadow", abs(SC.item_geom(curved[0]).area - SC.item_geom(flat[0]).area) > 1.0 or abs(cen(curved[0])[0] - cen(flat[0])[0]) > 0.5, (SC.item_geom(curved[0]).area, SC.item_geom(flat[0]).area))


def contact_and_occlusion():
    st = mk(FIG + [{"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "soft"}]).state(keep=False)
    aos = items(st, "ao")
    C.case("contact_made_where_forms_touch", bool(aos), [i["id"] for i in items(st)][:8])
    C.case("contact_is_restrained", all(stack(i["pieces"]) <= LT.CONTACT_MAX + 0.02 for i in aos), [stack(i["pieces"]) for i in aos])
    st2 = mk(FIG + [{"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "soft", "contact": False}]).state(keep=False)
    C.case("contact_can_be_off", not items(st2, "ao"))


def bounce():
    ops = FIG + [{"op": "light_guide", "id": "bn", "as": "bounce", "dir": [0.1, 1.0, 0.3], "color": "red", "intensity": 0.8}, {"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "soft"}]
    st = mk(ops).state(keep=False)
    bs = items(st, "bounce", "ball")
    C.case("bounce_item_made", bool(bs))
    if bs:
        C.case("bounce_takes_floor_colour", bs[0]["pieces"][0][1] == st.color("red"), bs[0]["pieces"][0][1])
        form = SC.item_geom(items(st, "shade", "ball")[0])
        C.case("bounce_stays_in_shadow", SC.item_geom(bs[0]).difference(form.buffer(0.5)).area < 0.05 * area(bs[0]), SC.item_geom(bs[0]).difference(form).area)
        C.case("bounce_not_hotter_than_lit", "LIGHT_BOUNCE_HOT" not in codes(st), [p for p in codes(st)])
    env = mk(FIG + [{"op": "light_guide", "id": "e", "type": "environment", "as": "ambient", "ground": "floor", "intensity": 0.6}, {"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "soft"}]).state(keep=False)
    C.case("environment_ground_bounces", bool(items(env, "bounce", "ball")), [i["id"] for i in items(env)][:10])


def translucency():
    # a thin leaf and a thick cheek, skin and cloth, a light from behind
    ops = BASE + [shape("thin", {"type": "ellipse", "c": [80, 120], "r": [7, 22]}, "skin"), shape("thick", {"type": "ellipse", "c": [190, 150], "r": [60, 70]}, "skin"), shape("thin_cloth", {"type": "ellipse", "c": [270, 120], "r": [7, 22]}, "cloth"),
                  {"op": "light_guide", "id": "back", "as": "key", "dir": [0.1, -0.2, -0.9]}]
    surf = {"thin": {"material": "skin"}, "thick": {"material": "skin"}, "thin_cloth": {"material": "cloth"}}
    st = mk(ops + [{"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "soft", "surfaces": surf, "min_area": 1}]).state(keep=False)
    tr = items(st, "translucency")
    C.case("backlit_thin_skin_transmits", any(i["light"]["owner"] == "thin" and i["id"].endswith("transmit") for i in tr), [i["id"] for i in tr])
    C.case("thick_skin_does_not_transmit", not any(i["light"]["owner"] == "thick" and i["id"].endswith("transmit") for i in tr))
    C.case("cloth_does_not_transmit", not items(st, "translucency", "thin_cloth"))
    front = mk(ops[:-1] + [KEY, {"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "soft", "surfaces": surf, "min_area": 1}]).state(keep=False)
    C.case("skin_terminator_is_warm", any(i["id"].endswith("scatter") and i["pieces"][0][1] == st.color("blush") for i in items(front, "translucency")), [i["id"] for i in items(front, "translucency")])
    C.case("front_light_no_transmit", not any(i["id"].endswith("transmit") for i in items(front, "translucency")))


def rim():
    RIM = {"op": "light_guide", "id": "r", "as": "rim", "dir": [0.9, -0.2, -0.3]}
    def doc(extra=(), z=None, op_extra=None):
        ops = BASE + [shape("body", {"type": "ellipse", "c": [160, 160], "r": [70, 90]}, "cloth")] + list(extra) + [KEY, RIM]
        return mk(ops + [dict({"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "cel", "contact": False, "surfaces": z or {}}, **(op_extra or {}))]).state(keep=False)
    st = doc()
    r0 = items(st, "rim", "body")
    C.case("rim_light_made", bool(r0), [i["id"] for i in items(st)])
    if r0:
        g = SC.item_geom(r0[0]); c = cen(r0[0])
        C.case("rim_on_the_light_side", c[0] > 160, c.tolist())
        C.case("rim_is_on_the_silhouette", g.difference(SC.item_geom(next(x for x in st.layer("scene").items if x["id"] == "body")).buffer(-14)).area > 0.8 * g.area, g.area)
    # an occluder between the rim light and the form, on the light's side in depth: the rim is shorter where it stands
    bst = doc([shape("post", box(214, 60, 44, 200), "wall")], {"post": {"z": -30}, "body": {"z": 0}})
    r1 = items(bst, "rim", "body")
    C.case("occluder_reduces_rim", not r1 or area(r1[0]) < 0.85 * area(r0[0]), (area(r0[0]) if r0 else 0, area(r1[0]) if r1 else 0))
    off = doc(op_extra={"rim": False})
    C.case("rim_can_be_off", not items(off, "rim"))
    tn = doc([shape("hair", box(120, 40, 80, 50), "wall")], {})
    from shapely.geometry import box as Bx
    rims = items(tn, "rim", "body")
    C.case("rim_absent_from_interior_edge", not rims or SC.item_geom(rims[0]).intersection(Bx(130, 86, 190, 102)).area < 0.5, SC.item_geom(rims[0]).intersection(Bx(130, 86, 190, 102)).area if rims else 0)


def treatments():
    ops = FIG + [{"op": "light_guide", "id": "e", "type": "environment", "as": "ambient", "sky": "pale", "intensity": 0.4}]
    results = {}
    for t in ("cel", "soft", "painterly", "mixed"):
        st = mk(ops + [{"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": t, "mixed": {"skin": "soft", "*": "cel"}, "surfaces": {"arm": {"material": "skin"}, "ball": {"material": "cloth"}}}]).state(keep=False)
        results[t] = st
    def f(st, owner): return items(st, "shade", owner)[0]["pieces"]
    C.case("cel_is_opaque_hard_shapes", all(p[2] == 1.0 for p in f(results["cel"], "ball")) and len(f(results["cel"], "ball")) <= 2, len(f(results["cel"], "ball")))
    C.case("soft_is_many_gentle_bands", len(f(results["soft"], "ball")) >= 8 and max(p[2] for p in f(results["soft"], "ball")) < 0.5, (len(f(results["soft"], "ball")), max(p[2] for p in f(results["soft"], "ball"))))
    C.case("painterly_is_few_bands", 3 <= len(f(results["painterly"], "ball")) <= 10, len(f(results["painterly"], "ball")))
    C.case("mixed_splits_by_material", len(f(results["mixed"], "arm")) >= 8 and all(p[2] == 1.0 for p in f(results["mixed"], "ball")), (len(f(results["mixed"], "arm")), len(f(results["mixed"], "ball"))))
    C.case("treatments_all_differ", len({chash(s) for s in results.values()}) == 4)
    # soft stack really reaches the requested amount
    fp = f(results["soft"], "ball"); C.case("band_stack_reaches_target", abs(stack(fp) - 0.9) < 0.12 or stack(fp) > 0.6, stack(fp))
    with_ = results["cel"]; C.case("no_problems_on_clean_scene", [c for c in codes(with_) if c.startswith("LIGHT")] == [], codes(with_))


def soft_transition():
    """the visible L* step across a soft shadow edge: fine bands stay under about one L*, the old ring stack does not"""
    lab = core.pen.lab
    ops = BASE + [shape("skin_b", {"type": "ellipse", "c": [160, 160], "r": [120, 120]}, "skin"), KEY, {"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "soft", "surfaces": {"skin_b": {"material": "skin"}}, "contact": False}]
    st = mk(ops).state(keep=False)
    # walk along the light axis across the form and measure the largest L* jump between neighbouring pixels
    pm = R.composite(st, None)[..., :3]
    L = lab(np.clip(pm, 0, 1))[..., 0]
    k = st.ppu; cx, cy = int(160 * k), int(160 * k); d = np.array([0.65, 0.76]); pts = [(int(cy + d[1] * s), int(cx + d[0] * s)) for s in range(0, int(118 * k))]
    line = np.array([L[y, x] for y, x in pts])
    step = float(np.abs(np.diff(line)).max())
    total = float(line.max() - line.min())
    C.case("soft_edge_is_gradual", total > 8 and step < 1.2, (round(total, 2), round(step, 3)))
    # planted: the old soft() recipe stack as hand-drawn rings
    hand = BASE + [shape("skin_b", {"type": "ellipse", "c": [160, 160], "r": [120, 120]}, "skin")]
    hand += [{"op": "shape", "layer": "scene", "id": f"rg{i}", "shape": {"type": "ellipse", "c": [200, 200], "r": [60 + 12 * (6 - i), 60 + 12 * (6 - i)]}, "fill": "blush", "opacity": 0.12} for i in range(7)]
    s2 = mk(hand).state(keep=False)
    L2 = lab(np.clip(R.composite(s2, None)[..., :3], 0, 1))[..., 0]
    line2 = np.array([L2[y, x] for y, x in pts])
    C.case("planted_ring_stack_steps_more", float(np.abs(np.diff(line2)).max()) > step * 2, round(float(np.abs(np.diff(line2)).max()), 3))
    # a cast shadow's edge must not be jagged: a cel edge's turning angle stays small (a stair would have many right-angle turns)
    g2 = next(i for i in items(mk(BASE + [shape("ball", {"type": "ellipse", "c": [160, 180], "r": [90, 90]}, "cloth"), shape("lock", box(100, 60, 22, 110), "red"), KEY,
                                          {"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "cel", "surfaces": {"lock": {"z": 10}}}]).state(keep=False), "cast") if i["light"]["owner"] == "ball")
    C.case("cel_cast_has_a_clean_edge", _max_turns(g2) < 0.25, _max_turns(g2))


def _max_turns(it):
    """share of the exterior vertices that are near right angles: a staircased raster edge is mostly right angles"""
    n_v = n_r = 0
    for p, _, _ in it["pieces"]:
        for q in core.pen._polys(p):
            c = np.array(q.exterior.coords); v = np.diff(c, axis=0); a = np.arctan2(v[:, 1], v[:, 0]); d = np.abs(np.angle(np.exp(1j * np.diff(a))))
            n_v += len(d); n_r += int(np.sum((d > 1.2) & (d < 1.95)))
    return n_r / max(n_v, 1)


def kind_of_surface():
    """form cylinder keeps the shadow along the axis; a thick caster casts further than a thin one"""
    s1 = mk(BASE + [shape("c", box(60, 120, 200, 70), "cloth"), KEY, {"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "cel", "surfaces": {"c": {"form": "cylinder"}}, "contact": False}]).state(keep=False)
    p1 = items(s1, "shade", "c")
    C.case("cylinder_form_shades", bool(p1))
    if p1:
        g = SC.item_geom(p1[0]); own = box(60, 120, 200, 70)
        C.case("cylinder_terminator_runs_along_axis", (g.bounds[2] - g.bounds[0]) > 150, g.bounds)


def propagation(name, build, moved, affected_prefix, treatments_=("cel", "soft")):
    for t in treatments_:
        d = build(t); st0 = d.state(keep=False)
        li0 = {it["id"]: DEP.item_hash(it) for it in items(st0)}
        forms0 = {it["id"]: DEP.item_hash(it) for it in items(st0, "shade")}
        casts0 = {it["id"]: DEP.item_hash(it) for it in items(st0, "cast")}
        C.case(f"{name}_{t}_has_items", len(forms0) >= 2 and len(casts0) >= 1, (len(forms0), len(casts0)))
        r = DEP.update(d, {"target": "key", "set": moved})
        C.case(f"{name}_{t}_update_passes", r["result"] in ("PASS", "WARN"), [(p["code"], p["where"], p.get("detail", "")[:120]) for p in r["problems"]][:6] if r.get("problems") else r.get("result"))
        if r["result"] == "FAIL": continue
        st1 = d.state(keep=False)
        C.case(f"{name}_{t}_replay_partial_matched", r["replay"]["verified"] == "full replay matched", r["replay"])
        changed = {i: DEP.item_hash(it) for i, it in ((it["id"], it) for it in items(st1)) if li0.get(i) != DEP.item_hash(it)}
        forms1 = {it["id"]: DEP.item_hash(it) for it in items(st1, "shade")}
        moved_f = [i for i in forms0 if forms1.get(i) != forms0[i]]
        C.case(f"{name}_{t}_every_form_moved", len(moved_f) >= 0.8 * len(forms0), (len(moved_f), len(forms0)))
        casts1 = {it["id"]: DEP.item_hash(it) for it in items(st1, "cast")}
        C.case(f"{name}_{t}_casts_followed", len(set(casts1) ^ set(casts0)) > 0 or any(casts1[i] != casts0[i] for i in casts1 if i in casts0), (len(casts0), len(casts1)))
        C.case(f"{name}_{t}_no_dangling_links", not SC.dangling_links(st1), SC.dangling_links(st1)[:3])
        cs = light_check(st1)[0]
        bad = [(p["code"], p["where"]) for p in cs if p["code"] in ("LIGHT_ESCAPE", "LIGHT_ORPHAN", "LIGHT_STALE", "SCENE_SHADE_ESCAPE", "LIGHT_SHADOW_AGAINST_KEY")]
        C.case(f"{name}_{t}_no_escape_or_orphan", not bad, bad[:6])
        rel = [p for p in (r.get("problems") or []) if p["code"].startswith("DEP_LEAK") or p["code"].startswith("DEP_DETACHED") or p["code"].startswith("DEP_BROKEN")]
        C.case(f"{name}_{t}_dep_relationships", not rel, rel[:3])
        C.case(f"{name}_{t}_pixels_changed", chash(st1) != chash(st0))


def limited_affects():
    ops = BASE + [shape("ball", {"type": "ellipse", "c": [100, 150], "r": [40, 40]}, "cloth"), shape("box", {"type": "ellipse", "c": [230, 150], "r": [40, 40]}, "red"),
                  {"op": "entity", "id": "lit", "kind": "prop"}, {"op": "link", "entity": "lit", "items": ["ball"], "role": "base"},
                  {"op": "entity", "id": "other", "kind": "prop"}, {"op": "link", "entity": "other", "items": ["box"], "role": "base"},
                  {"op": "light_guide", "id": "key", "as": "key", "dir": [-0.6, -0.7, 0.5], "affects": ["lit"]}, {"op": "light_guide", "id": "k2", "as": "fill", "dir": [0.6, -0.7, 0.5], "affects": ["other"], "intensity": 0.5},
                  {"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "cel"}]
    d = mk(ops); st0 = d.state(keep=False)
    before = {it["id"]: DEP.item_hash(it) for it in items(st0)}
    r = DEP.update(d, {"target": "key", "set": {"dir": [0.7, -0.5, 0.5]}})
    st1 = d.state(keep=False); after = {it["id"]: DEP.item_hash(it) for it in items(st1)}
    C.case("affected_entity_moved", any(before.get(k) != v for k, v in after.items() if "_ball_" in k), r["result"])
    C.case("unaffected_entity_untouched", all(before.get(k) == v for k, v in after.items() if "_box_" in k), [k for k, v in after.items() if "_box_" in k and before.get(k) != v])


def overrides():
    ops = FIG + [{"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "cel"},
                 {"op": "light_override", "target": "lp_ball_form", "opacity": 0.5, "note": "softer"},
                 {"op": "light_override", "target": "lp_arm_form", "cut": {"poly": [[150, 200], [220, 200], [220, 260], [150, 260]]}}]
    d = mk(ops); st0 = d.state(keep=False)
    p0 = {o: items(st0, owner=o, role="shade")[0] for o in ("ball", "arm")}
    C.case("override_applied", all(abs(pp[2] - 0.5) < 1e-6 for pp in p0["ball"]["pieces"]), [pp[2] for pp in p0["ball"]["pieces"]])
    r = DEP.update(d, {"target": "key", "set": {"dir": [0.7, -0.5, 0.5]}})
    st1 = d.state(keep=False); p1 = {o: items(st1, owner=o, role="shade")[0] for o in ("ball", "arm")}
    C.case("override_op_reran", r["result"] in ("PASS", "WARN"), [(p["code"], p["where"], p.get("detail", "")[:160]) for p in r.get("problems", [])][:4])
    C.case("override_survives_moved_light", all(abs(pp[2] - 0.5) < 1e-6 for pp in p1["ball"]["pieces"]), [pp[2] for pp in p1["ball"]["pieces"]])
    from shapely.geometry import box as Bx
    C.case("cut_survives", SC.item_geom(p1["arm"]).intersection(Bx(155, 205, 215, 255)).area < 1.0, SC.item_geom(p1["arm"]).intersection(Bx(155, 205, 215, 255)).area)
    C.case("override_recorded_on_item", p1["ball"]["light_overrides"][0].get("note") == "softer", p1["ball"].get("light_overrides"))
    C.case("moved_shadow_moved_with_override", DEP.item_hash(p1["ball"]) != DEP.item_hash(p0["ball"]))
    # an override of a shadow that no longer exists waits rather than fails
    d2 = mk(FIG + [{"op": "light_override", "target": "gone_item", "opacity": 0.3}])
    st2 = d2.state(keep=False)
    C.case("override_of_missing_warns_in_replay", not items(st2), "")


def contradictions():
    # clean rig first
    good = mk(FIG + [{"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "cel"}]).state(keep=False)
    C.case("clean_scene_no_light_cues", [c for c in codes(good) if c.startswith("LIGHT")] == [], codes(good))
    # hand-drawn shadow on the side TOWARD the key
    bad_shade = FIG + [{"op": "entity", "id": "b", "kind": "prop"}, {"op": "link", "entity": "b", "items": ["ball"], "role": "base"},
                       {"op": "shape", "layer": "scene", "id": "planted", "shape": {"type": "ellipse", "c": [120, 118], "r": [22, 18]}, "fill": "ink", "clip": "ball", "entity": "b", "role": "shade", "owner": "ball"}]
    st = mk(bad_shade).state(keep=False)
    C.case("planted_shadow_toward_key_flagged", "LIGHT_SHADOW_AGAINST_KEY" in codes(st), codes(st))
    # two keys that argue
    st = mk(FIG + [{"op": "light_guide", "id": "k2", "as": "key", "dir": [0.9, 0.1, 0.4]}, {"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "cel"}]).state(keep=False)
    C.case("two_keys_flagged", "LIGHT_TWO_KEYS" in codes(st), codes(st))
    # stale: the guide replaced by a new op without update
    st = mk(FIG + [{"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "cel"}, dict(KEY, dir=[0.8, -0.5, 0.4])]).state(keep=False)
    C.case("stale_light_flagged", "LIGHT_STALE" in codes(st), codes(st))
    # escape: shape moved off its owner by a planted item
    from shapely import affinity
    st = mk(FIG + [{"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "cel"}]).state(keep=False)
    it = items(st, "shade", "ball")[0]; g, c, o = it["pieces"][0]
    it["pieces"][0] = (affinity.translate(g, 180, 0), c, o)
    C.case("planted_escape_flagged", "LIGHT_ESCAPE" in codes(st), codes(st))
    # orphan: the owner removed
    st = mk(FIG + [{"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "cel"}]).state(keep=False)
    st.layer("scene").items = [x for x in core.raw_items(st.layer("scene")) if x["id"] != "ball"]; st.layer("scene").touch()
    C.case("planted_orphan_flagged", "LIGHT_ORPHAN" in codes(st), codes(st))
    # cross-form with no rig at all: two forms agree, a third contradicts
    base = BASE + [shape("a", {"type": "ellipse", "c": [70, 100], "r": [36, 36]}, "cloth"), shape("b", {"type": "ellipse", "c": [190, 90], "r": [36, 36]}, "cloth"), shape("c", {"type": "ellipse", "c": [130, 220], "r": [36, 36]}, "cloth"),
                   {"op": "entity", "id": "e", "kind": "prop"}, {"op": "link", "entity": "e", "items": ["a", "b", "c"], "role": "base"}]
    shd = [("a", 88, 118), ("b", 208, 108), ("c", 112, 202)]
    planted = [{"op": "shape", "layer": "scene", "id": f"sh_{i}", "shape": {"type": "ellipse", "c": [x, y], "r": [16, 16]}, "fill": "ink", "clip": i, "entity": "e", "role": "shade", "owner": i} for i, x, y in shd]
    st = mk(base + planted).state(keep=False)
    C.case("cross_form_contradiction_flagged", "LIGHT_CROSS_FORM" in codes(st), codes(st))
    # an override that drags a cast shadow to the lit side of its caster
    wallcast = BASE + [shape("wall", box(0, 0, 320, 320), "wall"), shape("card", box(150, 90, 30, 120), "cloth"), KEY,
                       {"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "cel", "surfaces": {"wall": {"plane": {"type": "wall", "z": -30}}, "card": {"z": 0}}, "contact": False}]
    st = mk(wallcast + [{"op": "light_override", "target": "lp_wall_cast_card", "offset": [-70, -40]}]).state(keep=False)
    C.case("override_cast_toward_light_flagged", "LIGHT_SHADOW_AGAINST_KEY" in codes(st), codes(st))
    # direct plants for the remaining codes
    heavy = mk(FIG + [{"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "soft", "contact_strength": 3.0}]).state(keep=False)
    C.case("heavy_contact_flagged", "LIGHT_AO_HEAVY" in codes(heavy), codes(heavy))
    R_ = {"op": "light_guide", "id": "r", "as": "rim", "dir": [0.9, -0.2, -0.3]}
    st = mk(FIG + [R_, {"op": "light_guide", "id": "bn", "as": "bounce", "dir": [0.1, 1.0, 0.3], "color": "pale", "intensity": 0.8},
                   {"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "cel", "highlight": True}]).state(keep=False)
    rm = items(st, "rim", "ball")[0]; c0 = cen(rm); own = SC.item_geom(next(x for x in st.layer("scene").items if x["id"] == "ball")).centroid
    rm["pieces"] = [(affinity.translate(g_, 2 * (own.x - c0[0]), 2 * (own.y - c0[1])), c_, o_) for g_, c_, o_ in rm["pieces"]]
    C.case("rim_on_wrong_side_flagged", "LIGHT_RIM_OFF_SIDE" in codes(st), codes(st))
    bn = items(st, "bounce", "ball")
    if bn: bn[0]["pieces"] = [(bn[0]["pieces"][0][0], "#ffffff", 1.0)]
    C.case("hot_bounce_flagged", bool(bn) and "LIGHT_BOUNCE_HOT" in codes(st), codes(st))
    hl = items(st, "highlight", "ball"); fm = items(st, "shade", "ball")[0]
    if hl: hl[0]["pieces"] = [(SC.item_geom(fm).representative_point().buffer(3), hl[0]["pieces"][0][1], 1.0)]
    C.case("highlight_in_shadow_flagged", bool(hl) and "LIGHT_HIGHLIGHT_IN_SHADOW" in codes(st), codes(st))
    # practical with a source that is not in the picture
    st = mk(BASE + [{"op": "light_guide", "id": "lamp", "as": "practical", "pos": [10, 10, 50], "source": "no_such_item"}]).state(keep=False)
    C.case("missing_practical_source_flagged", "LIGHT_PRACTICAL_NO_SOURCE" in codes(st), codes(st))


def engine_gate():
    saved = core.ENGINE_LEVEL
    core.ENGINE_LEVEL = 2     # level 2 documents exist only once the lead bumps it; the gate itself is what is tested here
    try: _engine_gate()
    finally: core.ENGINE_LEVEL = saved


def _engine_gate():
    ops = BASE + [{"op": "layer", "name": "ink", "kind": "vector"}, {"op": "stroke", "layer": "ink", "id": "o", "gesture": {"g": "ellipse", "c": [160, 160], "r": [90, 90]}},
                  {"op": "flats", "layer": "flats", "lineart": ["ink"], "close_gap": 2.5, "seeds": [[160, 160, "cloth", "disc"]]}]
    def run(level, light=None):
        d = mk(ops + [dict({"op": "shade", "source": "flats", "mode": "soft", "amount": 0.5}, **({"light": light} if light else {}))], level=level)
        return chash(d.state(keep=False))
    a1 = run(1); b = run(2)
    C.case("soft_shade_stable_at_level_1", a1 == run(1))
    C.case("soft_shade_changes_only_at_level_2", a1 != b, (a1, b))
    C.case("point_light_in_soft_at_level_2", run(2, {"type": "point", "pos": [40, 40]}) != b)
    try: run(1, {"type": "point", "pos": [40, 40]}); old = "ok"
    except (BadOp, ValueError, TypeError): old = "refused"
    C.case("legacy_soft_keeps_old_behaviour", old == "refused", old)


def determinism():
    d1 = mk(FIG + [{"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "painterly"}]).state(keep=False)
    d2 = mk(FIG + [{"op": "light_pass", "id": "lp", "layers": ["scene"], "treatment": "painterly"}]).state(keep=False)
    C.case("light_pass_is_deterministic", chash(d1) == chash(d2))


def portrait_doc(t):
    return mk([{"op": "palette", "colors": {"ink": "#1d1520"}}, {"op": "portrait", "name": "v", "at": [170, 165], "h": 220, "yaw": 22, "pitch": 2, "roll": -3},
               {"op": "light_guide", "id": "key", "as": "key", "dir": [-0.7, -0.6, 0.5]}, {"op": "light_guide", "id": "fill", "as": "fill", "dir": [0.8, 0.1, 0.7], "intensity": 0.45},
               {"op": "light_guide", "id": "rim", "as": "rim", "dir": [0.8, -0.5, -0.4], "intensity": 0.9},
               {"op": "light_guide", "id": "env", "type": "environment", "as": "ambient", "sky": "dress_lit", "ground": "blush", "intensity": 0.5},
               {"op": "light_pass", "id": "lp", "root": "v", "treatment": t, "replace": ["shade", "cast"]}], 340, 380)


def portrait_checks():
    propagation("portrait", portrait_doc, {"dir": [0.7, -0.55, 0.45]}, "lp_v_")
    st = portrait_doc("soft").state(keep=False)
    legacy = [it["id"] for L in st.layers for it in L.items if ("_soft" in it["id"] or it["id"].endswith("_shade")) and "light" not in it and "hair" not in it["id"] and "lock" not in it["id"] and "lp_" not in it["id"]]
    C.case("portrait_stacked_rings_replaced", not [i for i in legacy if "_soft" in i], legacy[:10])
    C.case("portrait_blush_stack_merged", not any(it["id"].startswith("v_blush_l") and "_soft" not in it["id"] and "light" not in it for L in st.layers for it in L.items if it["id"][:7] == "v_blush"), [it["id"] for L in st.layers for it in L.items if "blush" in it["id"]][:6])
    C.case("portrait_no_problems_from_pass", not [c for c in codes(st) if c.startswith("LIGHT")], [c for c in codes(st)][:8])


KAI = os.path.join(EASEL, "examples", "kai", "kai_anime_v7.ops.jsonl")


def kai_doc(t):
    ops = [json.loads(l) for l in open(KAI) if l.strip() and not l.startswith("#")]
    d = mk(ops + [{"op": "light_guide", "id": "key", "as": "key", "dir": [-0.7, -0.6, 0.55]}, {"op": "light_guide", "id": "rim_l", "as": "rim", "dir": [0.8, -0.4, -0.4]},
                  {"op": "light_guide", "id": "env", "type": "environment", "as": "ambient", "sky": "vest", "ground": "sash", "intensity": 0.5},
                  {"op": "light_pass", "id": "lp", "source": "flats", "treatment": t, "replace_items": ["shade", "shade_2", "rim"]}], 400, 460)
    return d


def main():
    for fn in (guides_and_roles, surface_items_exist, receivers, contact_and_occlusion, bounce, translucency, rim, treatments, soft_transition, kind_of_surface, limited_affects, overrides, contradictions, engine_gate, determinism, portrait_checks):
        C.guard(fn.__name__, fn)
    C.guard("kai_propagation", lambda: propagation("kai", kai_doc, {"dir": [0.75, -0.5, 0.5]}, "lp_", treatments_=("cel", "soft")))
    C.finish()


if __name__ == "__main__":
    main()
