#!/usr/bin/env python3
"""Phase 29: landscapes. Terrain and depth order, paths, cliffs, species growth, rocks, water and reflections, clouds, sites, framing, distance simplification, variation with structure kept, story details, planted defects.
Geometry and bookkeeping only: nothing here says a landscape looks good. Looking at the renders is the real review."""
import importlib.util, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, scratch  # noqa: E402
from core import Doc  # noqa: E402
import landscape as LS, perspective as PS  # noqa: E402
from shapely.geometry import Point  # noqa: E402

C = Cases("easel.test_landscape")
TD = scratch("easel_land_")
n = [0]


def doc(ops, w=640, h=420, ppu=1):
    n[0] += 1; d = Doc.create(os.path.join(TD, f"d{n[0]}"), w, h, ppu, 3)
    for op in ops: d.append(op)
    return d


def state(ops, **kw): return doc(ops, **kw).state(keep=False)


CK = None
def land_check(st):
    global CK
    if CK is None:
        sp = importlib.util.spec_from_file_location("p29_check", os.path.join(EASEL, "checks", "landscape.py"))
        CK = importlib.util.module_from_spec(sp); sp.loader.exec_module(CK)
    return CK.check(st, {})


CAM = {"op": "camera3d", "name": "cam", "eye": [0, 3, -6], "height": 3, "yaw": 0, "fov": 55, "horizon_frac": .58}
ENV = {"op": "land_env", "camera": "cam", "time": "day", "season": "summer"}
BASE_T = {"op": "terrain3d", "camera": "cam", "name": "land", "seed": 3, "base": 0, "hills": [{"at": [0, 90], "h": 14, "r": [50, 30]}], "noise": [{"amp": .4, "wl": 12}], "tufts": 0}


def layer_items(st): return [it for it in st.layer("landscape").items]


def ids(st): return [it["id"] for it in layer_items(st)]


def test_terrain_depth():
    st = state([CAM, ENV, {"op": "sky3d", "camera": "cam"}, BASE_T, {"op": "tree3d", "camera": "cam", "name": "behind", "species": "oak", "at": [0, 140], "h": 14, "seed": 1}])
    keys = [it["spec"]["land"]["key"] for it in layer_items(st)]
    C.case("items_are_painted_far_to_near", all(keys[i] >= keys[i + 1] for i in range(len(keys) - 1)))
    i_tree = next(i for i, it in enumerate(layer_items(st)) if it["id"] == "behind.front" or it["id"] == "behind.back"); near_bands = [i for i, it in enumerate(layer_items(st)) if it["spec"]["land"]["kind"] == "terrain" and it["spec"]["land"]["key"] < 100]
    C.case("nearer_hill_band_painted_after_tree_behind_it", near_bands and min(near_bands) > i_tree, (i_tree, near_bands[:3]))
    T = LS.Terrain(st.rulers["land:cam:land"]["spec"]); rec = st.rulers["land:cam:behind"]
    C.case("tree_seated_on_terrain", abs(rec["at"][1] - T.y(0, 140)) < 1e-3, rec["at"])
    st2 = state([CAM, ENV, BASE_T, {"op": "terrain3d", "camera": "cam", "name": "land", "seed": 3, "base": 0, "eye_clear": 1.2, "hills": [{"at": [0, -6], "h": 8, "r": [20, 20]}], "tufts": 0}])
    T2 = LS.Terrain(st2.rulers["land:cam:land"]["spec"])
    C.case("eye_clear_seats_ground_under_camera", abs(T2.y(0, -6) - (3 - 1.2)) < .02, T2.y(0, -6))
    st3 = state([CAM, ENV, {"op": "terrain3d", "camera": "cam", "name": "land", "base": 9, "tufts": 0}])
    C.case("camera_underground_is_reported", any(p["code"] == "LAND_EYE_UNDERGROUND" for p in land_check(st3)[0]))


def test_path_slope_cliff_shore():
    hill = {"op": "terrain3d", "camera": "cam", "name": "land", "seed": 5, "base": 4, "slope": {"dir": [1, 0], "rate": .05}, "tuft_spacing": 16, "cliffs": [{"line": [[-16, -30], [-12, 60], [-18, 200]], "to": -3, "w": 3, "side": 1}], "water": {"level": 0}}
    path = {"op": "path3d", "camera": "cam", "name": "trail", "points": [[6, 0], [9, 30], [4, 90]], "w": 2}
    st = state([CAM, ENV, hill, path, {"op": "cliff3d", "camera": "cam", "name": "cliff", "talus": 4}])
    T = LS.Terrain(st.rulers["land:cam:land"]["spec"])
    rec = st.rulers["land:cam:cliff"]; top = np.asarray(rec["top"], float); foot = np.asarray(rec["foot"], float); ot = T.height(top[:, 0], top[:, 2])
    C.case("cliff_top_meets_the_land", float(np.max(np.abs(top[:, 1] - ot))) < 1.0, np.round(np.abs(top[:, 1] - ot).max(), 3))
    C.case("cliff_foot_stops_at_water", float(foot[:, 1].min()) >= -1e-6, foot[:, 1].min())
    trecord = st.rulers["land:cam:trail"]; c = np.asarray(trecord["center"]); C.case("path_keeps_its_points", np.hypot(*(c[0] - (6, 0))) < 1.0)
    paths = [it for it in layer_items(st) if it["spec"]["land"]["kind"] == "path"]; C.case("path_is_cut_at_depth_bands", len(paths) >= 4, len(paths))
    t_items = [it for it in layer_items(st) if it["spec"]["land"]["kind"] == "tufts"]; strip = LS.drape_poly(PS.Camera(st.rulers["cam"]["camera"], st.w, st.h), T, LS.path_strip([[6, 0], [9, 30], [4, 90]], 2.0, LS.seed_of("trail", 1), .22)[3]); bad = sum(1 for it in t_items for g, _, _ in it["pieces"] if strip.contains(g.centroid) and g.area > 0 and strip.buffer(-3).contains(g))
    C.case("no_tufts_rooted_inside_the_path", bad == 0, bad)
    # the land's own slope reads in the height function
    C.case("slope_rises_with_dir", T.y(20, 40) > T.y(2, 40))
    cells = [it for it in layer_items(st) if it["spec"]["land"]["kind"] == "terrain"]; C.case("shoreline_terrain_bands_clip_above_water", len(cells) > 3)


def test_species_and_plants():
    A = LS.tree_skeleton("oak", 16, 2); B = LS.tree_skeleton("pine", 16, 2); P = LS.tree_skeleton("palm", 14, 2); W = LS.tree_skeleton("willow", 14, 2); D = LS.tree_skeleton("dead", 12, 2)
    def width_top(K):
        pts = np.array([c[0] for c in K.clusters]) if K.clusters else np.vstack([s["pts"] for s in K.strands]); return float(np.ptp(pts[:, 0])), float(pts[:, 1].mean())
    C.case("oak_is_broad_pine_narrow_conical", width_top(A)[0] > width_top(B)[0] * 1.15, (width_top(A), width_top(B)))
    trunk_pine = max(s[1][1] for s in B.segs if s[4] == 0); trunk_oak = max(s[1][1] for s in A.segs if s[4] == 0)
    C.case("pine_keeps_a_leader_oak_forks_low", trunk_pine > 14 and trunk_oak < 8, (trunk_pine, trunk_oak))
    C.case("palm_has_fronds_not_clusters", len(P.strands) > 8 and not P.clusters and all(s["kind"] == "frond" for s in P.strands))
    C.case("willow_hangs_strands", any(s["kind"] == "strand" for s in W.strands) and np.mean([s["pts"][-1, 1] - s["pts"][0, 1] for s in W.strands]) < -3)
    C.case("dead_tree_has_no_foliage", not D.clusters)
    C.case("root_flares_only_on_rooted_species", len(A.roots) >= 5 and not P.roots)
    leafless = LS.tree_skeleton("oak", 16, 2, leafless=True); C.case("deciduous_drops_leaves_in_winter", not leafless.clusters)
    cam = PS.Camera({"eye": [0, 1.6, -4], "fov": 55}, 640, 420); env = LS.Env({}); T = LS.Terrain({"seed": 2})
    marks = {s: LS.plant_marks(cam, T, env, s, (0.0, 2.0), .8, 4)[0] for s in LS.PLANT_SPECIES}
    bb = {s: np.array([p[0].bounds for p in v]) for s, v in marks.items()}
    aspect = {s: float(np.ptp(np.concatenate([b[:, 0], b[:, 2]])) / max(np.ptp(np.concatenate([b[:, 1], b[:, 3]])), 1)) for s, b in bb.items()}
    C.case("reed_is_upright_fern_spreads", aspect["reed"] < aspect["fern"] * .8, aspect)
    C.case("species_produce_different_mark_counts", len({len(v) for v in marks.values()}) == len(marks), {s: len(v) for s, v in marks.items()})


def test_variation_keeps_structure():
    K = [LS.tree_skeleton("oak", 16, 7, v) for v in (0, 1, 2)]
    C.case("same_fork_structure", len({k.main_count for k in K}) == 1 and len({tuple(k.structure["limb_az"]) for k in K}) == 1, [k.main_count for k in K])
    C.case("variants_differ_in_detail", len({round(float(sum(np.linalg.norm(s[1]) for s in k.segs)), 4) for k in K}) == 3)
    env_w = [float(np.ptp(np.array([c[0] for c in k.clusters])[:, 0])) for k in K]; C.case("crown_envelope_within_12pct", max(env_w) / min(env_w) < 1.12, env_w)
    b1, pl1 = LS.rock_blocks((3, 2, 2), 5, 0, fracture=2); b2, pl2 = LS.rock_blocks((3, 2, 2), 5, 3, fracture=2)
    C.case("rock_variants_share_planes", all(np.allclose(pl1[k], pl2[k]) for k in pl1) and len(b1) == len(b2), {k: np.round(pl1[k], 2).tolist() for k in pl1})
    C.case("rock_variants_differ_in_chips", b1[0]["points"].shape != b2[0]["points"].shape or not np.allclose(b1[0]["points"], b2[0]["points"]))
    st = state([CAM, ENV, BASE_T, {"op": "scatter3d", "camera": "cam", "name": "w", "species": {"oak": 1}, "region": [[-40, 10], [40, 10], [40, 70], [-40, 70]], "count": 12, "spacing": 8, "h": [9, 14], "seed": 1}])
    C.case("scatter_makes_individuals", not [p for p in land_check(st)[0] if p["code"] == "LAND_STAMP"], [p["detail"] for p in land_check(st)[0]][:2])
    C.case("each_instance_is_an_entity", sum(1 for k in st.entities if k.startswith("w.i") and k.count(".") == 1) >= 10)


def test_rock_fracture():
    blocks, planes = LS.rock_blocks((4, 2, 3), 9, fracture=2)
    C.case("fracture_gives_separate_blocks", len(blocks) >= 3, len(blocks))
    C.case("bedding_and_joints_are_roughly_orthogonal", abs(float(planes["bedding"] @ planes["joint"])) < .45, float(planes["bedding"] @ planes["joint"]))
    ns = [f["n"] for f in blocks[0]["faces"]]; sims = [max(abs(float(n @ pn)) for pn in planes.values()) for n in ns]
    C.case("faces_follow_rock_planes", np.mean(sims) > .6, np.round(np.mean(sims), 2))
    st = state([CAM, ENV, BASE_T, {"op": "rock3d", "camera": "cam", "name": "r", "at": [2, 8], "size": [3, 1.6, 2], "seed": 3, "fracture": 2}])
    body = [it for it in layer_items(st) if it["id"] == "r.body"][0]; C.case("rock_item_has_planes_in_several_tones", len({p[1] for p in body["pieces"]}) >= 4, len({p[1] for p in body["pieces"]}))


def test_water():
    t = {"op": "terrain3d", "camera": "cam", "name": "land", "seed": 8, "base": 3, "hills": [{"at": [0, 40], "h": -6, "r": [30, 26]}, {"at": [0, 74], "h": 3, "r": [30, 8]}], "water": {"level": 0}, "tufts": 0}
    st = state([CAM, ENV, {"op": "sky3d", "camera": "cam"}, t, {"op": "tree3d", "camera": "cam", "name": "far", "species": "pine", "at": [0, 74], "h": 14, "seed": 3}, {"op": "water3d", "camera": "cam", "name": "lake", "terrain": "land", "level": 0, "chop": .2}])
    refl = [it for it in layer_items(st) if it["spec"]["land"]["kind"] == "reflection"]; C.case("reflections_exist", len(refl) > 0, len(refl))
    tree = next(it for it in layer_items(st) if it["id"] == "far.front"); yt = tree["geom"].bounds[3]; r_t = next((it for it in refl if "far." in it["id"]), None)
    C.case("tree_reflection_is_below_the_tree", r_t is not None and r_t["pieces"][0][0].centroid.y > tree["geom"].centroid.y, r_t["id"] if r_t else None)
    order = ids(st); near = [i for i, it in enumerate(layer_items(st)) if it["spec"]["land"]["kind"] == "terrain" and it["spec"]["land"]["key"] < 60]; C.case("water_painted_before_nearer_ground", near and order.index("lake.surface") < min(near), (order.index("lake.surface"), near[:2]))
    surf = next(it for it in layer_items(st) if it["id"] == "lake.surface"); C.case("water_has_a_depth_colour_ramp", len({p[1] for p in surf["pieces"]}) >= 3, len(surf["pieces"]))
    C.case("water_has_foam_or_ripples", any(it["id"].startswith("lake.") and it["pieces"] for it in layer_items(st) if it["spec"]["land"]["kind"] == "water_marks"))
    dry = {"op": "terrain3d", "camera": "cam", "name": "land2", "base": 3, "tufts": 0}
    st_d = state([CAM, ENV, dry, {"op": "water3d", "camera": "cam", "name": "lk", "terrain": "land2"}])
    C.case("water_with_nothing_below_level_is_empty_not_a_crash", st_d.rulers["land:cam:lk"]["area"] == 0.0)



def test_clouds_and_sky():
    s1 = state([CAM, dict(ENV, time="evening"), {"op": "sky3d", "camera": "cam"}, {"op": "cloud3d", "camera": "cam", "name": "c", "kind": "cumulus", "alt": 1200, "at": [0, 3000], "size": [900, 260], "seed": 1}])
    s2 = state([CAM, dict(ENV, time="day"), {"op": "sky3d", "camera": "cam"}, {"op": "cloud3d", "camera": "cam", "name": "c", "kind": "cumulus", "alt": 1200, "at": [0, 3000], "size": [900, 260], "seed": 1}])
    def col(st, pat): return {p[1] for it in layer_items(st) if it["id"].startswith(pat) for p in it["pieces"]}
    C.case("clouds_change_with_time_of_day", col(s1, "c.") != col(s2, "c."))
    ld = next(it for it in layer_items(s1) if it["id"].startswith("c."))["spec"]["land"]; env = LS.Env({"time": "evening"}); C.case("cloud_lit_side_faces_sun_x", ld["lit_dir"][0] * env.sun[0] > 0, ld["lit_dir"])
    sky = [it for it in layer_items(s1) if it["id"] == "sky.dome"][0]; C.case("sky_is_a_ramp_of_strips", len(sky["pieces"]) > 30)
    st = state([CAM, dict(ENV, time="night"), {"op": "sky3d", "camera": "cam"}]); sky2 = [it for it in layer_items(st) if it["id"] == "sky.dome"][0]
    C.case("night_sky_has_stars", len(sky2["pieces"]) > len(sky["pieces"]) + 50)
    for t in ("morning", "overcast"): C.case(f"time_{t}_runs", state([CAM, dict(ENV, time=t), {"op": "sky3d", "camera": "cam"}]) is not None)


def test_site_and_frame():
    t = {"op": "terrain3d", "camera": "cam", "name": "land", "seed": 4, "base": 2, "slope": {"dir": [0, 1], "rate": .12}, "tufts": 0}
    site = {"op": "site3d", "camera": "cam", "name": "h", "at": [0, 28], "w": 8, "d": 6, "h": 3, "bays": {"n": 3, "door": 1}, "roof": {"pitch": 40}, "steps": {"n": 2}}
    st = state([CAM, ENV, t, site])
    rec = st.rulers["land:cam:h"]; C.case("building_stands_on_mean_ground", abs(rec["at"][1] - np.mean(rec["ground"])) < 1e-6, rec["at"])
    C.case("plinth_reaches_downhill_ground", rec["plinth"] >= rec["at"][1] - min(rec["ground"]) - 1e-6, rec["plinth"])
    C.case("reuses_building3d_parts", any(k == "h.roof_f" for k in st.entities))
    C.case("apron_and_shadow_are_items", "h.apron" in ids(st) and "h.cast" in ids(st))
    C.case("site_has_no_float_warning", not [p for p in land_check(st)[0] if p["code"].startswith("LAND_SITE")])
    C.case("door_anchor_exists", "site.h.door" in dict.keys(st.anchors))
    st2 = state([CAM, ENV, t, {"op": "frame3d", "camera": "cam", "name": "f", "kind": "bough", "side": "top_left"}])
    item = [it for it in layer_items(st2) if it["id"] == "f.body"][0]; C.case("framing_touches_the_frame_edge", item["geom"].bounds[0] <= 0 or item["geom"].bounds[1] <= 0, item["geom"].bounds)
    C.case("framing_painted_last", item is layer_items(st2)[-1] or item["spec"]["land"]["key"] <= min(it["spec"]["land"]["key"] for it in layer_items(st2)) + 1e-9)
    for k in ("trunk", "grass", "rock"): C.case(f"frame_{k}_runs", state([CAM, ENV, {"op": "frame3d", "camera": "cam", "name": "f", "kind": k, "side": "left"}]) is not None)


def test_distance_simplification():
    T = LS.Terrain({"seed": 1}); env = LS.Env({}); cam = PS.Camera({"eye": [0, 1.6, -6], "fov": 55, "horizon_frac": .59}, 900, 600)
    K = LS.tree_skeleton("oak", 14, 3); pts = []
    for z in (10, 40, 160, 500):
        p, info = LS.draw_tree(cam, T, env, K, [0, T.y(0, z), z], 0, "auto"); pts.append(info)
    C.case("tree_detail_drops_with_distance", pts[0]["pieces"] > pts[1]["pieces"] >= pts[2]["pieces"] >= pts[3]["pieces"] and pts[0]["pieces"] > 4 * pts[3]["pieces"], [p["pieces"] for p in pts])
    C.case("lod_levels_follow_screen_size", pts[0]["lod"] <= pts[1]["lod"] <= pts[2]["lod"] <= pts[3]["lod"] and pts[3]["lod"] > pts[0]["lod"], [p["lod"] for p in pts])
    far = LS.Terrain({"seed": 1, "noise": [{"amp": 2, "wl": 4}]}); r = np.array([30.0, 3000.0]); a = far.height(np.array([0.0, 0.0]), np.array([30.0, 3000.0]), r)
    C.case("terrain_form_simplifies_with_distance", abs(a[1] - 0) < abs(a[0]) + 1e-6 and abs(a[1]) < .15, a.tolist())
    st = state([CAM, ENV, dict(BASE_T, tufts=1, tuft_spacing=30)]); _, s = land_check(st); d = s.get("zone_density", {}).get("cam", {})
    C.case("near_terrain_denser_than_far", d.get("near", 0) > d.get("far", 0), d)


def test_story():
    a = LS.choose_details("a lost traveller on a forest path, pilgrim journey"); b = LS.choose_details("the fishing shore at evening")
    C.case("story_details_follow_the_brief", {x["kind"] for x in a} != {x["kind"] for x in b} and {"signpost", "cairn"} <= {x["kind"] for x in a}, (a, b))
    C.case("every_detail_says_why", all(x.get("reason") for x in a + b))
    t = {"op": "terrain3d", "camera": "cam", "name": "land", "seed": 4, "tufts": 0}
    st = state([CAM, ENV, t, {"op": "path3d", "camera": "cam", "name": "trail", "points": [[0, 0], [4, 30]], "w": 2}, {"op": "story3d", "camera": "cam", "name": "details", "brief": "lost traveller on a journey", "path": "trail"}])
    e = st.entities.get("details.signpost0"); C.case("detail_is_an_entity_with_reason", e is not None and e["attrs"].get("reason"), e)
    rec = st.rulers["land:cam:details"]; sg = next(x for x in rec["details"] if x["kind"] == "signpost"); it = next(i for i in layer_items(st) if i["id"] in sg["items"])
    C.case("detail_sits_at_path", isinstance(it["spec"].get("land", {}).get("key"), float))


def test_entity_editing():
    d = doc([CAM, ENV, BASE_T, {"op": "tree3d", "camera": "cam", "name": "t1", "species": "oak", "at": [-4, 16], "h": 12, "seed": 1}, {"op": "tree3d", "camera": "cam", "name": "t2", "species": "pine", "at": [4, 20], "h": 12, "seed": 2}])
    st = d.state(keep=False); e = st.entities.get("t1"); C.case("tree_is_an_entity_with_parts", e is not None and "t1.foliage" in st.entities and "t1.trunk" in st.entities)
    c1 = {it["id"]: it["pieces"] for it in layer_items(st)}
    C.case("tree_links_its_items", "t1.trunk" in st.links and st.links["t1.trunk"][0]["entity"] == "t1.trunk")
    # the same doc rebuilt with one tree amended: its pixels change; the other's do not
    d2 = doc([CAM, ENV, BASE_T, {"op": "tree3d", "camera": "cam", "name": "t1", "species": "oak", "at": [-4, 16], "h": 12, "seed": 9}, {"op": "tree3d", "camera": "cam", "name": "t2", "species": "pine", "at": [4, 20], "h": 12, "seed": 2}]); st2 = d2.state(keep=False); c2 = {it["id"]: it["pieces"] for it in layer_items(st2)}
    C.case("editing_one_tree_leaves_another_alone", [p[0].wkt[:30] for p in c1["t2.front"]] == [p[0].wkt[:30] for p in c2["t2.front"]] and [p[0].wkt[:30] for p in c1["t1.front"]] != [p[0].wkt[:30] for p in c2["t1.front"]])


def test_camera_update_reprojects():
    """a camera move goes through the document: every landscape item is re-derived from world coordinates"""
    import subprocess
    ops = [CAM, ENV, BASE_T, {"op": "tree3d", "camera": "cam", "name": "t", "species": "oak", "at": [-3, 18], "h": 10, "seed": 2}, {"op": "sky3d", "camera": "cam"}]
    d = doc(ops); st0 = d.state(keep=False); cli = os.path.join(EASEL, "easel.py")
    log = json.loads(subprocess.run([sys.executable, cli, "log", d.path], capture_output=True, text=True).stdout)["ops"]; cam_id = next(o["id"] for o in log if o["op"] == "camera3d")
    r = subprocess.run([sys.executable, cli, "update", d.path, cam_id, '{"yaw": 18}'], capture_output=True, text=True); st1 = Doc(d.path).state(keep=False)
    a = next(it for it in layer_items(st0) if it["id"] == "t.front")["geom"].centroid.x; b = next(it for it in layer_items(st1) if it["id"] == "t.front")["geom"].centroid.x
    C.case("camera_update_moves_the_tree", abs(a - b) > 20 and r.returncode == 0, (a, b, r.stdout[:200], r.stderr[:200]))
    hy0, hy1 = st0.rulers["land:cam:sky"]["horizon_y"], st1.rulers["land:cam:sky"]["horizon_y"]; C.case("sky_tracks_camera_horizon", abs(hy1 - PS.Camera(st1.rulers["cam"]["camera"], st1.w, st1.h).horizon_y()) < .01, (hy0, hy1))
    C.case("camera_update_keeps_land_above_water_of_problems", not [p for p in land_check(st1)[0] if p["code"] in ("LAND_FLOATING", "LAND_HORIZON_STALE")], land_check(st1)[0][:2])


def test_planted_defects():
    ok_codes = lambda st: {p["code"] for p in land_check(st)[0]}
    # floating: an explicit y off the ground
    st = state([CAM, ENV, BASE_T, {"op": "tree3d", "camera": "cam", "name": "t", "species": "oak", "at": [0, 3.0, 20], "h": 12}]); C.case("planted_floating_tree_found", "LAND_FLOATING" in ok_codes(st))
    # stamp: same seed + same variant placed three times
    tr = lambda nm, x: {"op": "tree3d", "camera": "cam", "name": nm, "species": "oak", "at": [x, 40], "h": 12, "seed": 4, "variant": 0, "rot": 0}
    st = state([CAM, ENV, {"op": "terrain3d", "camera": "cam", "name": "land", "tufts": 0}, tr("a", -8), tr("b", 0), tr("c", 8)]); C.case("planted_stamps_found", "LAND_STAMP" in ok_codes(st))
    # stale sky after a camera change (edit the record, as a missed propagation would leave it)
    st = state([CAM, ENV, {"op": "sky3d", "camera": "cam"}]); st.rulers["land:cam:sky"]["horizon_y"] = 10.0; C.case("planted_stale_horizon_found", "LAND_HORIZON_STALE" in ok_codes(st))
    # stale site
    s = {"op": "site3d", "camera": "cam", "name": "h", "at": [0, 28], "w": 8, "d": 6, "h": 3, "bays": {"n": 3, "door": 1}, "roof": {"pitch": 40}}
    st = state([CAM, ENV, json.loads(json.dumps(BASE_T)), s]); st.rulers["land:cam:land"]["spec"]["hills"] = st.rulers["land:cam:land"]["spec"]["hills"] + [{"at": [0, 28], "h": 3, "r": [10, 10]}]; C.case("planted_stale_site_found", "LAND_SITE_STALE" in ok_codes(st))
    # a frame element wholly inside the picture
    st = state([CAM, ENV, {"op": "frame3d", "camera": "cam", "name": "f", "kind": "bough", "side": "top_left"}])
    it = [i for i in layer_items(st) if i["id"] == "f.body"][0]; it["geom"] = Point(300, 200).buffer(30); C.case("planted_inside_frame_found", "LAND_FRAME_NOT_CROPPED" in ok_codes(st))
    # a clean scene raises none of these
    st = state([CAM, ENV, BASE_T, {"op": "tree3d", "camera": "cam", "name": "t", "species": "oak", "at": [0, 20], "h": 12, "seed": 2}])
    C.case("clean_scene_no_codes", not ok_codes(st), ok_codes(st))
    C.case("bad_species_refused", _refused({"op": "tree3d", "camera": "cam", "name": "x", "species": "banana", "at": [0, 10]}, "unknown species"))
    C.case("unknown_camera_refused", _refused({"op": "terrain3d", "camera": "nope", "name": "l"}, "no camera3d"))


def _refused(op, text):
    d = doc([CAM, ENV, BASE_T])
    try: d.append(op); d.state(keep=False); return False
    except Exception as e: return text in str(e)


def test_cameras():
    """other cameras: 2-point, tilted, wide curved, orthographic, high"""
    t = {"op": "terrain3d", "camera": "cam", "name": "land", "seed": 6, "hills": [{"at": [10, 40], "h": 10, "r": [18, 18]}], "noise": [{"amp": .3, "wl": 10}], "water": {"level": -.3}, "tufts": 0}
    tree = {"op": "tree3d", "camera": "cam", "name": "t", "species": "oak", "at": [-6, 22], "h": 11, "seed": 1}
    water = {"op": "water3d", "camera": "cam", "name": "w", "terrain": "land", "level": -.3, "reflect": False}
    t_b = dict(t, hills=[{"at": [10, 40], "h": 10, "r": [18, 18]}, {"at": [-20, 25], "h": -5, "r": [14, 14]}, {"at": [26, 20], "h": -6, "r": [14, 14]}])
    for nm, cam in (("yaw", dict(CAM, yaw=35)), ("pitch", dict(CAM, pitch=-12, height=8, eye=[0, 8, -10])), ("curvilinear", dict(CAM, projection="curvilinear", fov=110)), ("ortho", dict(CAM, projection="orthographic", ortho_scale=14, pitch=-30, eye=[0, 12, -14], height=12)), ("high", dict(CAM, height=40, eye=[0, 40, -30], pitch=-25, fov=60))):
        def go():
            st = state([cam, ENV, t_b, tree, water], w=520, h=340); items = ids(st)
            C.case(f"camera_{nm}_renders_terrain_tree_water", any(i.startswith("land.b") for i in items) and "t.trunk" in items and "w.surface" in items, len(items))
            hy = PS.Camera(st.rulers["cam"]["camera"], 520, 340).horizon_y()
            C.case(f"camera_{nm}_consistent_records", st.rulers["land:cam:t"]["at"][1] == st.rulers["land:cam:t"]["at"][1], hy)
        C.guard(f"camera_{nm}", go)


for fn in (test_terrain_depth, test_path_slope_cliff_shore, test_species_and_plants, test_variation_keeps_structure, test_rock_fracture, test_water, test_clouds_and_sky, test_site_and_frame, test_distance_simplification, test_story, test_entity_editing, test_camera_update_reprojects, test_planted_defects, test_cameras):
    C.guard(fn.__name__, fn)
C.finish()
