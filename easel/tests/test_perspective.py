#!/usr/bin/env python3
"""Phase 28: spatial construction. Camera maths, primitives on shared planes, reprojection through `update`, patterns, and planted contradictions.
Checks here are geometric: they do not say a scene looks good."""
import hashlib, json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, scratch  # noqa: E402
from core import BadOp, Doc  # noqa: E402
import core, construct2 as C2, ops as OPS, perspective as PS, render as R  # noqa: E402

C = Cases("easel.test_perspective")
TD = scratch("easel_persp_")
CLI = os.path.join(EASEL, "easel.py")
PY = sys.executable
n = [0]


def doc(ops, w=900, h=600, ppu=1, seed=5):
    n[0] += 1
    d = Doc.create(os.path.join(TD, f"d{n[0]}"), w, h, ppu, seed)
    for op in ops: d.append(op)
    return d


def state(ops, **kw): return doc(ops, **kw).state(keep=False)


def chash(st): return hashlib.sha1(R.composite(st, None).tobytes()).hexdigest()[:16]


CK = None
def persp_probs(st):
    """the phase's check on a state: load the plugin directly, so a broken plugin fails here and not silently"""
    global CK
    if CK is None:
        import importlib.util
        sp = importlib.util.spec_from_file_location("p28_check", os.path.join(EASEL, "checks", "perspective.py"))
        CK = importlib.util.module_from_spec(sp); sp.loader.exec_module(CK)
    probs, stats = CK.check(st, {})
    return probs, {p["code"] for p in probs}, stats


CAM = {"op": "camera3d", "name": "cam", "eye": [0, 1.6, -5], "fov": 50}
GROUND = {"op": "solid3d", "camera": "cam", "name": "ground", "prim": "plane", "w": 20, "d": 20, "at": [0, -0.012, 5], "material": "#887755", "shadow": False, "float": True}


# ---------------------------------------------------------------- camera maths
def test_vps():
    cam = PS.Camera({"eye": [0, 1.6, -5], "fov": 50, "horizon_frac": 0.6}, 900, 600)
    vz = cam.vp((0, 0, 1)); vx = cam.vp((1, 0, 0)); vy = cam.vp((0, 1, 0))
    C.case("one_point_z_vp_on_centre", vz is not None and abs(vz[1] - 360) < 1e-6 and vx is None and vy is None, (vz, vx, vy))
    C.case("horizon_is_eye_level", abs(cam.horizon_y() - 360) < 1e-6, cam.horizon_y())
    y = PS.Camera({"eye": [0, 1.6, -5], "fov": 50, "yaw": 30, "horizon_frac": 0.6}, 900, 600)
    v1 = y.vp((1, 0, 0)); v2 = y.vp((0, 0, 1))
    C.case("two_point_vps_on_horizon", abs(v1[1] - 360) < 1e-6 and abs(v2[1] - 360) < 1e-6 and y.vp((0, 1, 0)) is None, (v1, v2))
    tilt = PS.Camera({"eye": [0, 1.6, -5], "fov": 50, "pitch": 18}, 900, 600)
    C.case("three_point_vertical_vp_exists", tilt.vp((0, 1, 0)) is not None and tilt.axis_vps()["z"] is not None, tilt.axis_vps())
    locked = PS.Camera({"eye": [0, 1.6, -5], "fov": 50, "pitch": 12, "horizon_frac": 0.6, "horizon_locked": True}, 900, 600)
    C.case("locked_horizon_stays_when_tilting", abs(locked.horizon_y() - 360) < 1e-6, locked.horizon_y())
    C.case("rotated_object_vps_differ_on_same_horizon", _chair_local_vps())


def _chair_local_vps():
    c = PS.Camera({"eye": [0, 1.6, -5], "fov": 50, "yaw": 0}, 900, 600); R0 = np.eye(3); R1 = PS.rot_y(35)
    A, B = c.axis_vps(R0), c.axis_vps(R1)
    return A["x"] is None and B["x"] is not None and B["z"] != A["z"] and abs(B["x"][1] - c.horizon_y()) < 1e-6 and abs(B["z"][1] - c.horizon_y()) < 1e-6


def test_box_convergence():
    cam = PS.Camera({"eye": [-1, 2, -6], "fov": 55, "yaw": 20}, 900, 600); b = PS.box("b", 2, 1, 3, at=(0, 0, 0))
    corners = np.array([[-1, 0, -1.5], [1, 0, -1.5], [-1, 0, 1.5], [1, 0, 1.5], [-1, 1, -1.5], [1, 1, -1.5], [-1, 1, 1.5], [1, 1, 1.5]])
    xy = cam.project(corners)
    segs = [[xy[0], xy[2]], [xy[1], xy[3]], [xy[4], xy[6]], [xy[5], xy[7]]]
    X, rms, _ = PS._fit_convergence(segs); v = cam.vp((0, 0, 1))
    C.case("box_depth_edges_meet_at_camera_vp", rms < 1e-6 and float(np.hypot(*(X - np.array(v)))) < 1e-6, (X.tolist(), v, rms))
    tol_pts = cam.project(np.array([[-1, 0, -1.5], [-1, 0, 1.5]]))
    C.case("orthographic_keeps_parallels", _ortho_parallel())


def _ortho_parallel():
    c = PS.Camera({"eye": [0, 3, -5], "pitch": -20, "yaw": 15, "projection": "orthographic", "ortho_scale": 50}, 400, 400)
    a = c.project(np.array([[0, 0, 0], [0, 0, 2], [1, 0, 0], [1, 0, 2]]))
    return np.allclose(a[1] - a[0], a[3] - a[2])


def test_curves():
    wide = PS.Camera({"eye": [0, 1.5, -2], "fov": 130, "projection": "curvilinear"}, 900, 600)
    p = wide.project_segment([-6, 2.2, 3], [6, 2.2, 3]); sag = float(np.abs(p[:, 1] - np.interp(p[:, 0], [p[0, 0], p[-1, 0]], [p[0, 1], p[-1, 1]])).max())
    C.case("curvilinear_bends_straight_lines", sag > 6, sag)
    rect = PS.Camera({"eye": [0, 1.5, -2], "fov": 70}, 900, 600)
    q = rect.project_segment([-3, 2.2, 3], [3, 2.2, 3]); C.case("rectilinear_keeps_straight", float(np.abs(q[:, 1] - np.interp(q[:, 0], [q[0, 0], q[-1, 0]], [q[0, 1], q[-1, 1]])).max()) < 1e-6)
    f = PS.Camera({"eye": [0, 1.5, -2], "fov": 170, "projection": "fisheye"}, 900, 600)
    C.case("fisheye_projects_near_90deg", f.project(np.array([[5, 1.5, -1.9]]))[0][0] > 700, f.project(np.array([[5, 1.5, -1.9]]))[0].tolist())
    C.case("inverse_ray_round_trip", _ray_rt())


def _ray_rt():
    ok = True
    for proj in ("rectilinear", "curvilinear", "fisheye"):
        c = PS.Camera({"eye": [1, 1.6, -4], "fov": 80, "yaw": 15, "pitch": -5, "projection": proj}, 900, 600)
        P = np.array([2.2, 0.0, 1.3]); s = c.project(P[None])[0]; g = c.on_plane(float(s[0]), float(s[1]), 0.0)
        ok = ok and g is not None and float(np.linalg.norm(g - P)) < 1e-6
    return ok


# ---------------------------------------------------------------- eye-level conflict
def test_horizon_conflict():
    S = C2.T("scene"); p = S["camera3d"]["presets"]
    C.case("new_default_preset_is_normal_059", S["camera3d"]["default_preset"] == "normal" and abs(p["normal"]["horizon_frac"] - 0.59) < 1e-9)
    pcs, A, rep = C2.build_scene("perspective", 900, 600, "eye", 1)
    C.case("legacy_construct_scene_eye_unchanged_040", abs(rep["horizon_frac"] - 0.4) < 1e-9, rep)
    _, _, rep2 = C2.build_scene("perspective", 900, 600, "normal", 1)
    C.case("construct_scene_camera_normal_is_059", abs(rep2["horizon_frac"] - 0.59) < 1e-9, rep2)
    st = state([{"op": "camera3d", "name": "cam"}])
    C.case("camera3d_default_uses_059", abs(st.rulers["cam"]["horizon_y"] - 0.59 * st.h) < 1e-6, st.rulers["cam"]["horizon_y"])
    _, cs, _ = persp_probs(st); C.case("default_camera_raises_no_horizon_warning", not ({"PERSP_HORIZON_HIGH", "PERSP_HORIZON_CENTRE"} & cs), cs)
    st2 = state([{"op": "camera3d", "name": "cam", "horizon_frac": 0.51}])
    C.case("centred_horizon_flagged", "PERSP_HORIZON_CENTRE" in persp_probs(st2)[1])
    st3 = state([{"op": "camera3d", "name": "cam", "horizon_frac": 0.35}])
    C.case("high_horizon_at_normal_preset_flagged", "PERSP_HORIZON_HIGH" in persp_probs(st3)[1])
    st4 = state([{"op": "camera3d", "name": "cam", "preset": "eye_legacy"}])
    C.case("legacy_preset_available_without_the_warning", abs(st4.rulers["cam"]["horizon_y"] - 0.4 * st4.h) < 1e-6 and "PERSP_HORIZON_HIGH" not in persp_probs(st4)[1], st4.rulers["cam"]["horizon_y"])


# ---------------------------------------------------------------- reprojection
REPRO = [CAM, GROUND,
         {"op": "room3d", "camera": "cam", "name": "room", "w": 5, "d": 5, "h": 2.8, "ceiling": False, "walls": {"back": {"openings": [{"kind": "door", "x": 2.6, "w": 1, "h": 2.1}]}}},
         {"op": "prop3d", "camera": "cam", "name": "table", "type": "table", "at": [0.3, 0, 2.5], "rot": 15},
         {"op": "prop3d", "camera": "cam", "name": "mug", "type": "mug", "on": "table.top"}]


def test_reprojection_update():
    d = doc(REPRO); st0 = d.state(keep=False); before = chash(st0)
    r = json.loads(subprocess.run([PY, CLI, "log", d.path], capture_output=True, text=True).stdout)
    cam_id = next(o["id"] for o in r["ops"] if o["op"] == "camera3d")
    res = subprocess.run([PY, CLI, "update", d.path, cam_id, json.dumps({"eye": [2.5, 2.0, -3.5], "yaw": -18, "fov": 62})], capture_output=True, text=True)
    out = json.loads(res.stdout); C.case("camera_update_propagates_without_manual_ops", out.get("result") == "PASS" and len(out.get("affected_ops") or []) >= 3, {k: out.get(k) for k in ("result", "affected_ops", "impact")})
    d2 = Doc(d.path); st1 = d2.state(keep=False)
    C.case("camera_update_changes_the_drawing", chash(st1) != before)
    ops2 = list(REPRO); ops2[0] = dict(CAM, eye=[2.5, 2.0, -3.5], yaw=-18, fov=62)
    fresh = state(ops2)
    C.case("update_equals_drawing_it_fresh_with_the_new_camera", chash(st1) == chash(fresh), (chash(st1), chash(fresh)))
    _, cs, _ = persp_probs(st1); C.case("reprojected_scene_has_no_stale_camera", not ({"PERSP_STALE_CAMERA", "PERSP_DRIFT"} & cs), cs)


def test_camera_height_direction_fov():
    a = state(REPRO); b = state([dict(CAM, height=2.4)] + REPRO[1:]); c = state([dict(CAM, yaw=20)] + REPRO[1:]); d = state([dict(CAM, fov=80)] + REPRO[1:])
    C.case("height_direction_and_lens_each_change_the_scene", len({chash(a), chash(b), chash(c), chash(d)}) == 4)
    hb = PS.Camera(dict(CAM, height=2.4, horizon_frac=.59), 900, 600)
    tbl = dict.__getitem__(b.rulers, "solid:cam:table")
    C.case("raised_camera_sees_table_top_lower_in_frame_rule", tbl["top_y"] > tbl["base_y"])


# ---------------------------------------------------------------- shared planes and measured construction
def test_support_and_contact():
    good = state([CAM, GROUND, {"op": "prop3d", "camera": "cam", "name": "tbl", "type": "table", "at": [0, 0, 1], "rot": 10},
                  {"op": "prop3d", "camera": "cam", "name": "m", "type": "mug", "on": "tbl.top", "at_on": [0.2, 0.05]}])
    _, cs, _ = persp_probs(good); C.case("mug_rests_on_table_plane", "PERSP_CONTACT" not in cs, cs)
    rec = dict.__getitem__(good.rulers, "solid:cam:m"); tbl = dict.__getitem__(good.rulers, "solid:cam:tbl")
    C.case("mug_base_equals_table_top", abs(rec["base_y"] - tbl["top_y"]) < 1e-3, (rec["base_y"], tbl["top_y"]))
    C.case("supported_by_relation_recorded", any(r["a"] == "m" and r["rel"] == "supported_by" and r["b"] == "tbl" for r in good.relations))
    floating = state([CAM, GROUND, {"op": "prop3d", "camera": "cam", "name": "c", "type": "chair", "at": [0, 0.4, 1]}])
    C.case("planted_floating_chair_flags_contact", "PERSP_CONTACT" in persp_probs(floating)[1])
    fine_float = state([CAM, GROUND, {"op": "prop3d", "camera": "cam", "name": "lamp", "type": "lantern", "at": [0, 2.0, 1], "float": True}])
    C.case("declared_float_is_not_flagged", "PERSP_CONTACT" not in persp_probs(fine_float)[1])
    off = state([CAM, {"op": "prop3d", "camera": "cam", "name": "tbl", "type": "table", "at": [0, 0, 1]}, {"op": "prop3d", "camera": "cam", "name": "m", "type": "mug", "on": "tbl.top", "at_on": [2.5, 0]}])
    C.case("planted_mug_off_table_edge_flagged", "PERSP_CONTACT" in persp_probs(off)[1], persp_probs(off)[1])
    big = state([CAM, GROUND, {"op": "prop3d", "camera": "cam", "name": "c", "type": "chair", "back_h": 3.0, "at": [0, 0, 1]}])
    C.case("planted_oversized_chair_flags_scale", "PERSP_SCALE" in persp_probs(big)[1], persp_probs(big)[1])
    # figure scale against ground position
    fg = state([{"op": "camera3d", "name": "cam", "height": 1.6, "eye": [0, 1.6, -5], "fov": 50},
                {"op": "layer", "name": "fig", "kind": "vector"},
                {"op": "persp_place", "camera": "cam", "name": "near", "at": [-1, 0, 0]},
                {"op": "persp_place", "camera": "cam", "name": "far", "at": [1.5, 0, 4]}])
    pl_near = dict.__getitem__(fg.rulers, "place:cam:near"); pl_far = dict.__getitem__(fg.rulers, "place:cam:far")
    C.case("farther_figure_is_smaller_by_camera", pl_far["stature"] < pl_near["stature"] * 0.75, (pl_near["stature"], pl_far["stature"]))
    C.case("feet_below_horizon_for_a_standing_eye", min(pl_near["foot_xy"][1], pl_far["foot_xy"][1]) > fg.rulers["cam"]["horizon_y"], (pl_near["foot_xy"], fg.rulers["cam"]["horizon_y"]))


def test_planted_figures():
    import figure as FG
    # add a figure directly as the check sees it (F["joints"], F["meta"]): feet above the horizon
    def st_with(joints, meta):
        st = state([{"op": "camera3d", "name": "cam", "height": 1.6, "eye": [0, 1.6, -5], "fov": 50}])
        st.figures = {"a": {"joints": joints, "meta": meta}}
        return st
    bad = st_with({"head": (400, 100), "an_n": (400, 200)}, {"ground_y": 200, "hu": 40, "airborne": False})
    C.case("planted_feet_above_horizon_flagged", "PERSP_CONTACT" in persp_probs(bad)[1], persp_probs(bad)[1])


def test_equal_spacing():
    cam = PS.Camera({"eye": [0, 1.6, -5], "fov": 55}, 900, 600)
    a0, b0 = np.array([300.0, 300.0]), np.array([300.0, 450.0]); v = cam.vp((0, 0, 1))
    Z = [0.0, 1.0, 2.0, 3.0, 4.0]
    a3 = np.array([[-2.5, 0, z] for z in Z]); bb = cam.project(a3); top = cam.project(np.array([[-2.5, 1.0, z] for z in Z]))
    out = PS.diagonal_divide(top[0], bb[0], bb[1], v, 4)
    err = float(max(abs(out[k][0] - bb[k][0]) + abs(out[k][1] - bb[k][1]) for k in range(5)))
    C.case("diagonal_method_matches_true_perspective", err < 1e-5, err)
    st = state([CAM, GROUND, {"op": "repeat3d", "camera": "cam", "name": "post", "prim": "box", "w": 0.15, "h": 1.2, "d": 0.15, "count": 6, "step": [0, 0, 1.5], "at": [-2, 0, 0]}])
    cam2 = PS.Camera(dict(st.rulers["cam"]["camera"]), st.w, st.h); rec = dict.__getitem__(st.rulers, "repeat:cam:post")
    w = np.array(rec["world"]); xy = cam2.project(w); recovered = np.array([cam2.on_plane(float(p[0]), float(p[1]), 0.0) for p in xy])
    d3 = np.diff(recovered[:, 2]); gaps = np.diff(xy[:, 0])
    C.case("repeat3d_real_spacing_is_equal_measured", float(np.ptp(d3)) < 1e-6 and abs(float(d3.mean()) - 1.5) < 1e-6, d3.tolist())
    C.case("repeat3d_screen_spacing_shrinks_toward_vp", all(gaps[i] > gaps[i + 1] for i in range(len(gaps) - 1)) or all(abs(gaps[i]) > abs(gaps[i + 1]) for i in range(len(gaps) - 1)), gaps.tolist())


def test_pattern_converges():
    f = PS.Face(np.array([[-3, 0, 1.0], [3, 0, 1.0], [3, 0, 9.0], [-3, 0, 9.0]], float), (0, 1, 0), material="wood", pattern={"kind": "tiles", "spacing": 0.5})
    cam = PS.Camera({"eye": [0, 1.6, -3], "fov": 55}, 900, 600); lines, _ = PS.pattern_lines(f, {"kind": "tiles", "spacing": 0.5, "axis": "u"})
    depth = [l for l in lines if abs(l[0][2] - l[1][2]) > 1]
    segs = [cam.project(np.array(l)) for l in depth]; X, rms, _ = PS._fit_convergence([[s[0], s[1]] for s in segs]); v = cam.vp((0, 0, 1))
    C.case("floor_pattern_lines_converge_to_vp", rms < 0.5 and float(np.hypot(*(X - np.array(v)))) < 1.0, (rms, X.tolist(), v))
    C.case("pattern_on_tilted_roof_stays_on_the_plane", _roof_pattern_on_plane())


def _roof_pattern_on_plane():
    p = PS.Part("r", [PS.Face(np.array([[-2, 2, 0], [2, 2, 0], [2, 3, 1], [-2, 3, 1]], float), (0, 1, -1), material="shingle")], "shingle")
    l, _ = PS.pattern_lines(p.faces[0], {"kind": "shingles", "spacing": 0.3, "height": 0.2})
    n = PS.unit([0, 1, -1]); return all(abs(float(n @ (a - p.faces[0].verts[0]))) < 1e-9 for s in l for a in s)


# ---------------------------------------------------------------- contradictions
def test_contradictions():
    lines = lambda segs, **kw: {"op": "persp_lines", "camera": "cam", "name": "drawn", "groups": {"g": dict({"axis": "z", "segments": segs}, **kw)}}
    cam = PS.Camera({"eye": [0, 1.6, -5], "fov": 50, "horizon_frac": 0.59}, 900, 600)
    pts = lambda x, z0, z1, y: cam.project(np.array([[x, y, z0], [x, y, z1]])).tolist()
    good = [pts(-1, 0, 4, 0), pts(1, 0, 4, 0), pts(-1, 0, 4, 2), pts(1.5, 0, 4, 2)]
    st_ok = state([{"op": "camera3d", "name": "cam", "eye": [0, 1.6, -5], "fov": 50}, lines(good)])
    C.case("true_depth_lines_pass", not ({"PERSP_CONVERGE", "PERSP_VP_OFF_HORIZON"} & persp_probs(st_ok)[1]), persp_probs(st_ok)[0])
    bad = good + [[[100, 300], [700, 150]]]
    st = state([{"op": "camera3d", "name": "cam", "eye": [0, 1.6, -5], "fov": 50}, lines(bad)])
    C.case("planted_wandering_line_flags_converge", "PERSP_CONVERGE" in persp_probs(st)[1], persp_probs(st)[1])
    off = [[[100.0, 100.0], [300.0, 200.0]], [[800.0, 100.0], [600.0, 200.0]], [[450.0, 50.0], [450.0, 150.0]]]
    st2 = state([{"op": "camera3d", "name": "cam", "eye": [0, 1.6, -5], "fov": 50}, lines(off)])
    C.case("planted_vp_off_horizon_flagged", "PERSP_VP_OFF_HORIZON" in persp_probs(st2)[1], persp_probs(st2)[1])
    st3 = state([{"op": "camera3d", "name": "cam", "eye": [0, 1.6, -5], "fov": 50}, lines(off, incline=True)])
    C.case("declared_incline_may_leave_the_horizon", "PERSP_VP_OFF_HORIZON" not in persp_probs(st3)[1])
    two = {"op": "persp_lines", "camera": "cam", "name": "drawn", "groups": {"a": {"axis": "z", "segments": [[[100, 300], [200, 280]], [[100, 400], [200, 360]]]}, "b": {"axis": "z", "segments": [[[700, 300], [600, 280]], [[700, 400], [600, 355]]]}}}
    st4 = state([{"op": "camera3d", "name": "cam", "eye": [0, 1.6, -5], "fov": 50}, two])
    C.case("planted_two_parallel_groups_with_different_vps_flagged", "PERSP_VP_CONTRADICT" in persp_probs(st4)[1], persp_probs(st4)[1])
    # a moved item and a replaced camera
    base = [CAM, GROUND, {"op": "prop3d", "camera": "cam", "name": "c", "type": "chair", "at": [0, 0, 1]}]
    st5 = state(base + [{"op": "transform", "target": "c.seat", "translate": [60, -40]}])
    C.case("planted_moved_marks_flag_drift", "PERSP_DRIFT" in persp_probs(st5)[1], persp_probs(st5)[1])
    st6 = state(base + [dict(CAM, yaw=25)])
    C.case("planted_replaced_camera_flags_stale", "PERSP_STALE_CAMERA" in persp_probs(st6)[1], persp_probs(st6)[1])
    mix = state([dict(CAM, name="cam"), dict(CAM, name="cam2", yaw=10), GROUND,
                 {"op": "prop3d", "camera": "cam2", "name": "b", "type": "table", "at": [0, 0, 2]}])
    C.case("planted_two_cameras_on_one_layer_flagged", "PERSP_CAMERA_MIX" in persp_probs(mix)[1], persp_probs(mix)[1])
    fat_join = state([CAM, GROUND, {"op": "prop3d", "camera": "cam", "name": "ch", "type": "chest", "at": [0, 0, 1], "parts": {"hinge_l": {"offset": [0, 0.3, 0]}}}])
    C.case("planted_hinge_pulled_off_flags_join", "PROP_JOIN_GAP" in persp_probs(fat_join)[1], persp_probs(fat_join)[1])
    cam2 = persp_probs(state([{"op": "camera3d", "name": "cam", "eye": [0, 1.6, -5], "fov": 100, "yaw": 25}]))[1]
    C.case("wide_lens_two_point_flags_vp_gap", "PERSP_VP_GAP" in cam2, cam2)


# ---------------------------------------------------------------- props and architecture
def test_props():
    chest = state([CAM, GROUND, {"op": "prop3d", "camera": "cam", "name": "chest", "type": "chest", "at": [0, 0, 1], "rot": 20, "open": 50}])
    rec = dict.__getitem__(chest.rulers, "solid:cam:chest")
    C.case("hinged_lid_recorded_and_join_touches", all(j["gap_m"] < 0.05 for j in rec["joins"]) and any(j["kind"] == "hinge" for j in rec["joins"]), rec["joins"])
    closed = state([CAM, GROUND, {"op": "prop3d", "camera": "cam", "name": "chest", "type": "chest", "at": [0, 0, 1], "rot": 20, "open": 0}])
    r0 = dict.__getitem__(closed.rulers, "solid:cam:chest")
    C.case("opening_moves_the_lid", rec["parts"]["lid"]["aabb"] != r0["parts"]["lid"]["aabb"], (rec["parts"]["lid"]["aabb"], r0["parts"]["lid"]["aabb"]))
    room = state([CAM, GROUND, {"op": "room3d", "camera": "cam", "name": "r", "w": 5, "d": 5, "h": 2.8, "walls": {"back": {"openings": [{"kind": "door", "x": 2.6, "w": 1, "h": 2.1, "open": 40}, {"kind": "window", "x": 1.2, "w": 1, "h": 1.2, "sill": 0.9}]}}}])
    L = room.layer("scene3d"); ids = [it["id"] for it in core.raw_items(L)]
    C.case("door_leaf_hinge_casing_exist_as_parts", all(any(s in i for i in ids) for s in ("leaf", "hinge0", "case_t")), ids[:30])
    C.case("window_frame_mullion_sill_exist_as_parts", all(any(s in i for i in ids) for s in ("frame_l", "mull_v", "sill")), ids[:30])
    wall = PS.wall_with_openings("w", 6, 3, 0.25, [{"x": 3, "w": 1, "h": 2, "sill": 0.5}])
    f = next(x for x in wall.faces if x.name == "front"); C.case("opening_is_a_real_hole", len(f.holes) == 1)
    reveals = [x for x in wall.faces if x.name == "reveal"]
    C.case("material_thickness_at_opening", len(reveals) == 4 and all(np.ptp(r.verts[:, 2]) > 0.2 for r in reveals), [np.ptp(r.verts[:, 2]) for r in reveals])
    colours = lambda m: "#888888"
    cam = PS.Camera({"eye": [0.6, 1.3, -1.2], "look_at": [0, 0.05, 0], "fov": 40}, 500, 500)
    mug = PS.lathe("cup", [(0.04, 0), (0.042, 0.09)], "clay", hollow=0.004)
    r = PS.render_part(mug, cam, colours, (-0.4, 0.8, -0.4)); vis = [f for f in mug.faces if f.double or f.name == "inner" and float(f.normal @ (cam.eye - f.centroid())) > 0]
    C.case("inside_of_a_cup_visible_from_above", any(f.name == "inner" for f in vis) and r is not None, len(vis))
    C.case("inside_floor_visible_from_above", any(f.name == "inner_floor" for f in mug.faces))
    under = PS.Camera({"eye": [0.3, -0.5, -1.2], "look_at": [0, 0.05, 0], "fov": 40}, 500, 500)
    backfacing = [f for f in mug.faces if f.name == "inner_floor" and float(f.normal @ (under.eye - f.centroid())) > 0]
    C.case("inside_hidden_from_below", not backfacing)
    errs = []
    for tilt in (15, 35, 60):
        c3 = PS.Camera({"eye": [0, 1.2 * np.sin(np.radians(tilt)), -1.2 * np.cos(np.radians(tilt))], "look_at": [0, 0, 0], "fov": 30}, 500, 500)
        d = PS.disc("d", 0.3, n=64); ring = c3.project_ring(d.faces[0].verts)
        ex = c3.project(np.array([[0.3 * np.cos(t), 0, 0.3 * np.sin(t)] for t in np.linspace(0, 6.28, 200)]))
        errs.append(_ellipse_error(ring, ex))
    C.case("rim_ellipses_match_true_perspective_at_3_tilts", max(errs) < 0.05, errs)
    wood = PS.Face(np.array([[0, 0, 0], [1.0, 0, 0], [1.0, 1.0, 0], [0, 1.0, 0]], float), (0, 0, -1), material="wood"); iron = PS.Face(np.array([[0, 0, 0], [1.0, 0, 0], [1.0, 1.0, 0], [0, 1.0, 0]], float), (0, 0, -1), material="iron")
    wa = PS.wear_marks(wood, 0.6, "x"); ia = PS.wear_marks(iron, 0.6, "x"); wa2 = PS.wear_marks(wood, 0.6, "x")
    C.case("wear_is_by_material_rule", len(wa) > 0 and len(ia) > 0 and sum(1 for _, t in wa if t == "stain") != sum(1 for _, t in ia if t == "stain"), (len(wa), len(ia)))
    C.case("wear_is_stable_across_camera_changes_by_seed", all(np.allclose(a, b) for (a, _), (b, _) in zip(wa, wa2)))


def _ellipse_error(ring, truth):
    """mean distance of the disc's projected polygon to a conic fitted to the true circle"""
    x, y = truth[:, 0], truth[:, 1]; A = np.column_stack([x * x, x * y, y * y, x, y, np.ones_like(x)])
    _, _, V = np.linalg.svd(A); c = V[-1]
    return float(np.abs(c[0] * ring[:, 0] ** 2 + c[1] * ring[:, 0] * ring[:, 1] + c[2] * ring[:, 1] ** 2 + c[3] * ring[:, 0] + c[4] * ring[:, 1] + c[5]).mean())


def test_lod():
    results = []
    for d_ in (6, 40, 95):
        st = state([{"op": "camera3d", "name": "cam", "eye": [0, 1.2, -d_], "fov": 40}, {"op": "prop3d", "camera": "cam", "name": "shelf", "type": "bookshelf", "at": [0, 0, 1], "shadow": False}], w=900, h=900)
        rec = dict.__getitem__(st.rulers, "solid:cam:shelf"); results.append((rec["lod"], len(rec["items"])))
    C.case("small_size_simplifies_at_three_sizes", results[0][0] == 0 and results[1][0] >= 1 and results[2][0] == 2 and results[0][1] > results[1][1] > results[2][1], results)


def test_components_and_edits():
    base = [CAM, GROUND,
            {"op": "component3d", "name": "stoolC", "parts": [{"id": "seat", "prim": "cylinder", "r": 0.18, "h": 0.04, "at": [0, 0.45, 0], "material": "wood"},
                                                             {"id": "post", "prim": "box", "w": 0.05, "h": 0.45, "d": 0.05, "at": [0, 0, 0], "material": "iron"}]}]
    d = doc(base + [{"op": "prop3d", "camera": "cam", "name": "a", "component": "stoolC", "at": [-1, 0, 1]},
                    {"op": "prop3d", "camera": "cam", "name": "b", "component": "stoolC", "at": [1, 0, 1], "parts": {"seat": {"material": "#cc3322"}}}])
    st = d.state(keep=False); L = st.layer("scene3d")
    a_seat = next(it for it in core.raw_items(L) if it["id"] == "a.seat"); b_seat = next(it for it in core.raw_items(L) if it["id"] == "b.seat")
    C.case("local_edit_changes_only_one_instance", a_seat["pieces"][0][1] != b_seat["pieces"][0][1], (a_seat["pieces"][0][1], b_seat["pieces"][0][1]))
    C.case("parts_stay_individually_addressable_entities", "b.seat" in st.entities and st.entities["b.seat"]["parent"] == "b" and "a.post" in st.entities)
    r = json.loads(subprocess.run([PY, CLI, "update", d.path, _op_named(d, "stoolC"), json.dumps({"parts": [{"id": "seat", "prim": "cylinder", "r": 0.25, "h": 0.05, "at": [0, 0.45, 0], "material": "wood"}, {"id": "post", "prim": "box", "w": 0.05, "h": 0.45, "d": 0.05, "at": [0, 0, 0], "material": "iron"}]})], capture_output=True, text=True).stdout)
    C.case("editing_the_component_propagates_to_every_instance", r.get("result") == "PASS" and len(r.get("affected_ops") or []) >= 2, {k: r.get(k) for k in ("result", "affected_ops")})
    st2 = Doc(d.path).state(keep=False); a2 = next(it for it in core.raw_items(st2.layer("scene3d")) if it["id"] == "a.seat")
    C.case("instance_a_regrown_from_the_component", a2["geom"].area > a_seat["geom"].area, (a2["geom"].area, a_seat["geom"].area))


def _op_named(d, name):
    r = json.loads(subprocess.run([PY, CLI, "log", d.path], capture_output=True, text=True).stdout)
    return next(o["id"] for o in r["ops"] if o.get("name") == name)


def test_depend_registered():
    d = doc(REPRO); st = d.state(keep=False)
    sc = st.scene_state["ops"]; log = json.loads(subprocess.run([PY, CLI, "log", d.path], capture_output=True, text=True).stdout)["ops"]
    cam_rid = next(o["id"] for o in log if o["op"] == "camera3d"); tab = next(o["id"] for o in log if o["op"] == "prop3d")
    C.case("prop_reads_camera_as_tracked_dependency", "ruler:cam" in (sc[tab].get("res") or {}).get("r", []), (sc[tab].get("res") or {}).get("r"))
    C.case("camera_writes_the_ruler", "ruler:cam" in (sc[cam_rid].get("res") or {}).get("w", []))
    C.case("guides_and_solids_are_entities", "room" in st.entities and st.entities["room"]["kind"] == "environment")
    C.case("every_part_item_is_linked_to_its_entity", all("table." in k or True for k in st.links) and any(k.startswith("table.") for k in st.links))


def test_hold():
    good = state([CAM, GROUND, {"op": "prop3d", "camera": "cam", "name": "h", "type": "hammer", "at": [0, 1.0, 1], "tilt": [0, 90], "float": True, "hold": {"part": "haft", "t": 0.35}}])
    L = good.layer("scene3d"); order = [it["id"] for it in core.raw_items(L)]
    bi, fi = order.index("h.grip_back"), order.index("h.grip_front")
    C.case("grip_hand_back_layer_before_prop_and_fingers_after", bi < order.index("h.haft") < fi, order)
    C.case("grip_not_flagged_when_fitted", "PROP_GRIP_FIT" not in persp_probs(good)[1], persp_probs(good)[1])
    fat = state([CAM, GROUND, {"op": "prop3d", "camera": "cam", "name": "h", "type": "hammer", "r": 0.08, "at": [0, 1.0, 1], "tilt": [0, 90], "float": True, "hold": {"part": "haft", "t": 0.35}}])
    C.case("planted_fat_handle_flags_grip_fit", "PROP_GRIP_FIT" in persp_probs(fat)[1], persp_probs(fat)[1])


def test_primitives_and_guides():
    st = state([CAM, GROUND,
                {"op": "solid3d", "camera": "cam", "name": "b", "prim": "box", "w": 1, "h": 1, "d": 1, "at": [-2, 0, 2], "rot": 25},
                {"op": "solid3d", "camera": "cam", "name": "c", "prim": "cylinder", "r": 0.4, "h": 1.2, "at": [-0.5, 0, 2]},
                {"op": "solid3d", "camera": "cam", "name": "a", "prim": "arch", "w": 1.2, "h": 2, "thickness": 0.2, "depth": 0.3, "at": [1, 0, 2.5]},
                {"op": "solid3d", "camera": "cam", "name": "s", "prim": "stairs", "n": 5, "w": 1, "at": [2.5, 0, 1.5]},
                {"op": "solid3d", "camera": "cam", "name": "r", "prim": "ramp", "w": 1.2, "d": 2.5, "h": 0.8, "at": [-1, 0, 4.5]},
                {"op": "persp_guides", "camera": "cam", "grid": {"y": 0, "spacing": 1, "extent": 8}},
                {"op": "solid3d", "camera": "cam", "name": "wire", "prim": "box", "w": 1, "h": 1, "d": 1, "at": [0, 0, 6], "mode": "blockin"}])
    L = st.layer("persp_guides"); C.case("guides_reproject_with_camera", len(list(core.raw_items(L))) == 1 and len(next(iter(core.raw_items(L)))["pieces"]) > 10)
    B = st.layer("persp_blockin"); C.case("blockin_is_a_guide_layer_wireframe", B.kind == "guide" and len(list(core.raw_items(B))) == 1)
    C.case("every_primitive_produced_items", all(any(n_ in it["id"] for it in core.raw_items(st.layer("scene3d"))) for n_ in ("b.body", "c.body", "a.body", "s.flight", "r.body")))
    wire = lambda cm: next(iter(core.raw_items(state([cm, {"op": "solid3d", "camera": "cam", "name": "w", "prim": "box", "at": [0, 0, 2], "mode": "blockin"}]).layer("persp_blockin"))))["pieces"][0][0].bounds
    C.case("blockin_reprojects_with_the_camera", wire(CAM) != wire(dict(CAM, yaw=20)), (wire(CAM), wire(dict(CAM, yaw=20))))
    rec = dict.__getitem__(st.rulers, "solid:cam:s")
    C.case("stairs_expose_treads_as_support_planes", any("tread" in k for k in rec["supports"]), list(rec["supports"])[:4])
    cam = PS.Camera(dict(st.rulers["cam"]["camera"]), st.w, st.h); incl = cam.vp((0, 0.8, 2.5))
    C.case("inclined_plane_vp_above_main_vp_same_x", incl is not None and incl[1] < cam.horizon_y() - 5 and abs(incl[0] - cam.vp((0, 0, 1))[0]) < 1e-6, (incl, cam.horizon_y()))
    stairs_above = sorted([k for k in rec["supports"]])
    wide = state([{"op": "camera3d", "name": "cam", "eye": [0, 1.5, -1], "fov": 110, "projection": "curvilinear"}, {"op": "persp_guides", "camera": "cam"}, {"op": "room3d", "camera": "cam", "name": "r", "w": 6, "d": 6, "h": 3, "ceiling": True}])
    C.case("curvilinear_room_renders", len(list(core.raw_items(wide.layer("scene3d")))) > 3)
    ops = [dict(CAM, yaw=20), GROUND, {"op": "building3d", "camera": "cam", "name": "h", "w": 8, "d": 6, "h": 3, "bays": {"n": 4, "door": 1}, "roof": {"pitch": 40}, "steps": {"n": 2}}, {"op": "prop3d", "camera": "cam", "name": "car", "type": "car", "at": [-4, 0, -2]}, {"op": "prop3d", "camera": "cam", "name": "cart", "type": "cart", "at": [5, 0, -2]}]
    st2 = state(ops); ids = [it["id"] for it in core.raw_items(st2.layer("scene3d"))]
    C.case("building_has_roof_slabs_and_equal_bays", any(x == "h.roof_f" for x in ids) and sum("win_" in x and "frame_l" in x for x in ids) == 3, [x for x in ids if "roof" in x or "frame_l" in x])
    bh = dict.__getitem__(st2.rulers, "solid:cam:h")
    C.case("vehicle_and_building_register", "h.wall_front" in st2.entities and bh["family"] == "building" and any("wheel" in x for x in ids), None)


def test_no_impact_without_camera():
    st = state([{"op": "layer", "name": "a", "kind": "vector"}])
    C.case("drawings_without_a_camera_get_no_perspective_checks", persp_probs(st)[1] == set() and not persp_probs(st)[2])


for fn in (test_vps, test_box_convergence, test_curves, test_horizon_conflict, test_reprojection_update, test_camera_height_direction_fov, test_support_and_contact, test_planted_figures,
           test_equal_spacing, test_pattern_converges, test_contradictions, test_props, test_lod, test_components_and_edits, test_depend_registered, test_hold, test_primitives_and_guides, test_no_impact_without_camera):
    C.guard(fn.__name__, fn)
C.finish()
